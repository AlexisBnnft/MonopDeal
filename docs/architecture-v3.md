# Architecture v3 — policy « candidate-centric » (spec concrete d'implementation)

Statut : **implementee** (2026-12-20), d'après `docs/plan-architecture-v3.md` section 2.
Complemente `docs/rl-architecture.md` (v2) — les deux architectures cohabitent :
les poids v2 (`monopdeal-ppo-v2` / `ln-resmlp-v1`) restent chargeables partout
( baseline champion ), la v3 est selectionnee par le tag `format` du JSON de poids
et par `arch` dans la config de reset du worker.

Principe : au lieu de scorer 128 indices globaux abstraits depuis un vecteur
de features agregees, on enumere les actions candidates valides au point de
decision courant (les memes enumerateurs que le driver : `contexts.ts`) et on
score chaque candidate avec ses propres features semantiques via un reseau
partage. Les logits par candidate sont **scatteres** dans le vecteur 128-d aux
indices primitifs correspondants : PPO, GAE, loss clippee et sampling restent
strictement identiques — seule la fonction `policy(obs, mask) -> logits` change
d'internals.

## 1. Dimensions (constantes partagees TS / Python)

| Constante | Valeur | Contents |
|---|---|---|
| `CARD_RAW` | 53 | features brutes par carte visible |
| `CARD_EMB` | 32 | embedding appris par carte (`Linear(53->32) + ReLU`) |
| `CTX_RAW` | 97 | features de contexte de jeu |
| `CTX_EMB` | 64 | vecteur contexte (`Linear(161->64) + ReLU`, entree = CTX_RAW + board 64d) |
| `CAND_RAW` | 143 | features brutes par candidate |
| `CAND_EMB` | 48 | embedding appris par candidate (`Linear(143->48) + ReLU`) |
| `MAX_ACTIONS` | 128 | espace d'actions primitif (inchange, spec v2 section 2.1) |
| `MAX_CARDS` | 128 | cap protocole cartes visibles (deck = 106) |
| `MAX_CANDS` | 40 | cap protocole candidates (max reel ~32 en turn-action) |

Board vector (64d) = Deep Sets pooling permutation-invariant sur les embeddings
cartes : `concat(meanpool(32), maxpool(32))`. (Le plan recommande le pooling
d'abord, attention en v3.1 si besoin.)

Scorer partage : `concat(cand_emb 48, ctx_emb 64) -> Linear(112->256) ReLU ->
Linear(256->256) ReLU -> Linear(256->256) ReLU -> Linear(256->1)` -> 1 logit par
candidate. Tete de valeur : `Linear(64->128) ReLU -> Linear(128->1)` depuis
`ctx_emb`.

## 2. Layout des features brutes

### 2.1 Carte (CARD_RAW = 53)

```
0..4    type one-hot 5 (property, property_wildcard, action, rent, money)
5..15   couleur one-hot 11 (10 PROPERTY_COLORS + index 10 = aucune)
16      wildcard multicolore (colors === 'all')
17      wildcard avec currentColor definie
18      valeur / 10
19..25  denomination money one-hot 7 (1,2,3,4,5,10 + index 25 = aucune)
26..29  location one-hot 4 (main, table, banque, defausse)
30      progression du set conteneur (propCount / SET_SIZE, 0 si pas sur table)
31      set conteneur complet
32      set conteneur avec maison ou hotel
33..42  type d'action one-hot 10 (meme ordre que FeatureEncoder v2)
43..52  couleurs de loyer multi-hot 10 (cartes rent ; wild rent = les 10)
```

Cartes visibles encodees : main du joueur (trie `sortHand`), sets de table de
tous les joueurs, banques de tous les joueurs (vue complete `getState()` sans
viewer — usage local RL ; en jeu live projete, banque adverse vide => features
denomination a 0, bankTotal/bankCount dans le contexte portent l'info),
orphelins (location table), defausse complete (`getFullDiscardPile()`).

### 2.2 Contexte (CTX_RAW = 97)

```
0..3    turnPhase one-hot 4 (draw, action, discard, waiting)
4       actionsRemaining / 3
5       min(turnNumber / 40, 1)
6       playerCount / 4
7       handSize / 15
8       drawPileCount / 40
9       isMyTurn
10..16  pendingAction type one-hot 7 (none, rent, debt_collector,
        its_my_birthday, deal_breaker, sly_deal, forced_deal)
17      pa.amount / 10
18..20  source du pending one-hot 3 (slot adversaire ; zero si none/moi)
21      le pending me cible
22      jsnChain present
23      jsnChain en attente de mon contre
24..29  decision kind one-hot 6 (turn-action, param, payment, discard,
        respond, rearrange)
30..41  paramKind one-hot 12 (11 ParamKinds + index 41 = aucun)
42      paramChainDepth / 4
43      amountOwed / 10 (dp.amountOwed ?? pa.amount ?? 0)
44      amountPaidSoFar / 10
45..54  progression de mes sets par couleur 10 (propCount / SET_SIZE)
55      mes sets complets / 3
56      mes sets a 1 carte de completion / 3
57      mes orphelins / 5
58      ma banque total / 20
59      ma banque count / 10
60..65  ma banque par denomination 6 (count / 3)
66      mon max billet / 10
67      mes billets >= 5M / 3
68..75  adversaire slot 0 : bankTotal/20, bankCount/10, maxBillet/10,
        billets>=5M/3, setsComplets/3, progressionMax, handCount/10,
        menace (sets a 1 de completion) / 3
76..83  adversaire slot 1 (idem)
84..91  adversaire slot 2 (idem)
92      activeCardId present dans ma main (chaine de param active)
93      discardPileCount / 40
94      mes cartes de table / 20
95      nb cartes visibles encodees / 40
96      somme handCount adverses / 30
```

### 2.3 Candidate (CAND_RAW = 143)

```
0..12   type candidate one-hot 13 (end-turn, play, bank, enter-rearrange,
        param-slot, param-cancel, pay-card, pay-finish, discard,
        respond-accept, respond-reject, rearrange-skip, rearrange-card)
13..65  carte impliquee : bloc CARD_RAW (53) reutilise
66..76  couleur cible one-hot 11 (10 + aucune)
77..80  adversaire cible one-hot 4 (3 slots + aucun)
81..133 carte cible : bloc CARD_RAW (53) reutilise
134     montant / 10 (loyer charge pour rent-color, valeur de la carte
        pour pay-card, restant du pour pay-finish, amountOwed pour
        respond-accept sur pending de paiement)
135     flag DTR (carte impliquee/cible = double_the_rent)
136     flag JSN (carte impliquee/cible = just_say_no)
137     flag house/hotel (carte impliquee = house ou hotel)
138     flag wildcard multicolore (carte impliquee)
139     valeur de la carte payee / 10 (pay-card)
140     overpayment resultant / 10 = max(0, paidSoFar + valeur - owed)
141     restant apres paiement / 10 = max(0, owed - paidSoFar - valeur)
142     progression du set si la carte etait jouee (play / couleur de
        wildcard ; (propCount+1) / SET_SIZE)
```

« Carte impliquee » : la carte de main pour play/bank/discard, la carte du pool
pour pay-card, le wildcard de table pour rearrange-card, `dp.activeCardId` pour
param-slot. « Carte cible » : `sem.targetCardId` / `sem.offeredCardId` /
`sem.dtrCardId` des candidates de param.

Blocs paiement (139..141) : **reparation du blocage n°1** (overpayment) — la
valeur de chaque carte payable et l'overpayment resultant sont embeddes par
candidate.

## 3. Semantique des candidates (types.ts)

`DecisionCandidate` gagne un champ optionnel `sem?: CandidateSem` :

```ts
interface CandidateSem {
  cardId?: string;           // carte impliquee (slots play/bank/pay/discard/rearrange)
  color?: PropertyColor;     // couleur cible (params couleur)
  targetPlayerId?: string;   // adversaire cible
  targetCardId?: string;     // carte cible (steal-card, fd-their-card)
  offeredCardId?: string;    // carte offered (fd-my-card)
  targetSetColor?: PropertyColor; // set cible (db-set, upgrade-set)
  dtrCardId?: string;        // DTR empile (rent-dtr)
  finishDtr?: boolean;       // clore le niveau rent-dtr
}
```

Rempli par les memes enumerateurs que le driver (`contexts.ts` :
`turnActionCandidates`, `paramSlotCandidates`, `paymentCandidates`,
`discardCandidates`, `rearrangeCandidates`) — source de verite unique, le driver
n'a pas à changer. Champ optionnel : le chemin v2 est intact.

Invariant verifie par les tests : `set(candIdx) == { j : mask[j] }` — chaque
index masque correspond exactement a une candidate.

## 4. Forward (identique TS `InferNetworkV3` et Python `TorchPolicyV3`)

```
card_embs = ReLU(Linear(53->32))(cards)                    # (N, 32)
board     = concat(meanpool(card_embs), maxpool(card_embs)) # (64,)
ctx_in    = concat(ctx_raw, board)                          # (161,)
ctx_emb   = ReLU(Linear(161->64))(ctx_in)                   # (64,)
cand_embs = ReLU(Linear(143->48))(cands)                   # (M, 48)
scorer_in = concat(cand_embs, ctx_emb broadcast)           # (M, 112)
logit_c   = MLP(112->256->256->256->1)(scorer_in)          # (M,)
logits128[candIdx[m]] = logit_c[m] ; -1e9 ailleurs (mask)
logprobs  = log_softmax(logits128)
value     = Linear(128->1)(ReLU(Linear(64->128)(ctx_emb)))
```

Cote Python, le scatter est fait par bmm avec une one-hot (B,128,M) masquee par
`candMask` (evite tout ecrasement par les entries paddées), puis
`masked_fill(~mask, -1e9)` par securite.

## 5. Format de poids `monopdeal-ppo-v3` (arch `cand-centric-v1`)

Meme convention que v2 : matrices row-major `[in, out]` aplaties (transposees
a l'export depuis `nn.Linear [out, in]`).

```json
{
  "format": "monopdeal-ppo-v3",
  "arch": "cand-centric-v1",
  "algorithm": "ppo-torch",
  "cardRaw": 53, "ctxRaw": 97, "candRaw": 143,
  "maxActions": 128, "maxCards": 128, "maxCands": 40,
  "checkpointId": "...", "trainedAt": "...",
  "weights": {
    "wc": [...], "bc": [...],     // card_emb  53*32, 32
    "wx": [...], "bx": [...],     // ctx_emb   161*64, 64
    "wk": [...], "bk": [...],     // cand_emb  143*48, 48
    "ws1": [...], "bs1": [...],   // scorer    112*256, 256
    "ws2": [...], "bs2": [...],   //           256*256, 256
    "ws3": [...], "bs3": [...],   //           256*256, 256
    "wo": [...], "bo": [...],     //           256*1, 1
    "wv1": [...], "bv1": [...],   // value     64*128, 128
    "wv2": [...], "bv2": [...]    //           128*1, 1
  }
}
```

`load_weights.py` dispatche sur `format` : v2 -> `load_v2_weights` (inchange,
champion actuel relu comme baseline), v3 -> `load_v3_weights`.

## 6. Protocole worker stdio v3

`ResetConfig` gagne `arch?: 'v2' | 'v3'` (defaut `'v2'`). En v3, la frame obs
binaire devient variable-length :

```
out: [0x01][ctx 97 x f32le][u32le nCards][cards nCards*53 x f32le]
          [u32le nCands][cands nCands*143 x f32le][candIdx nCands x i32le]
          [mask 128 x u8][f64le reward][u8 flags][u32le turns]
          [u16le ctxLen][ctx utf8]
```

flags / reward / turns / context : identiques a v2. En fin d'episode
(`done`) : ctx zeros, nCards=0, nCands=0, mask tout faux. Le mode JSON-lines
legacy emet les memes champs en JSON. Cote Python, `WorkerEnv(arch='v3')`
parse la frame et padde dans un obs dict a formes fixes :
`ctx (97,)`, `cards (128,53)`, `cardMask (128,)`, `cands (40,143)`,
`candMask (40,)`, `candIdx (40,)` — le mask 128 reste separe
(`action_masks()`), inchange pour PPO.

## 7. Format de demos `monopdeal-demos-v3` (ragged)

Ecrit par `record.ts` / `record-dagger.ts --format v3` :

```
ctx.f32        f32le, N*97
cards.f32      f32le, totalCards*53      card-off.i32  i32le, N+1 offsets
cands.f32      f32le, totalCands*143     cand-off.i32  i32le, N+1 offsets
cand-idx.i32   i32le, totalCands         (index primitif par candidate)
actions.i32    i32le, N                  (index primitif choisi)
meta.json      {format: 'monopdeal-demos-v3', count, dims, ...}
```

`pretrain.py --arch v3` : cross-entropy sur les logprobs scatteres (meme NLL
que v2 — le softmax sur 128 masque est mathematiquement le softmax sur les
candidates), target = position de l'action dans candIdx.

## 8. Cablage

- Worker `episode.ts` : seats policy et paquet obs dispatchent sur la version
  du reseau charge (`loadPolicy.ts` : factory `loadPolicyNet(doc)` ->
  `{version: 2|3, net}` + `encodeForPolicy` / `forwardPolicy`).
- Arena (`arena-runner.ts`, `eval-arena.ts`) : driving inchange (argmax ->
  index), seul le forward dispatche.
- `DriverPolicyStrategy` (jeu live) : **non cable en v3 dans cette passe** —
  follow-up (le cablage « Expert » est le WIP d'une autre session).
- `train.py --arch v3` : `TorchPolicyV3` + `WorkerEnv(arch='v3')` ; PPO
  inchange dans son principe (abstraction obs v2/v3 dans `ppo.py`).

## 9. Risques connus

- Debit : le forward v3 score M candidates au lieu d'1 passe (plan section 4,
  « ÷2–3 ») ; la frame obs v3 est ~10x plus grande que v2 (cartes visibles).
  A mesurer sur M5 ; mitigations possibles : cap de la defausse encodee,
  pooling par location, batching.
- Tous les poids v2 sont invalides pour la v3 (arch differente) — le champion
  v2 reste evalualable comme baseline via le dispatch de format.
