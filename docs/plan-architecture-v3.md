# Plan — Architecture v3 « candidate-centric » pour dépasser HeuristicAI

> Document de proposition. Statut : **Phase 1 implémentée le 2026-12-20** —
> spec concrete et état d'implémentation dans `docs/architecture-v3.md`.
> Décision prise : candidate-centric direct (Phase 1), code écrit pendant le
> run scale-6, builds/évals lourds après son verdict. Rédigé le 2026-12-20.
> Le contexte complet de la campagne est en section 0 ; l'historique chiffré
> détaillé vit aussi dans le scratchpad de session `monopdeal-campaign-state.md`
> et dans les `run-meta.json` / `train-log.txt` de chaque run sous
> `packages/python-rl/data/checkpoints/`.

---

## 0. Contexte de la campagne (pourquoi ce plan existe)

**Objectif.** Construire une policy RL qui **dépasse le bot heuristique de
l'utilisateur** (« HeuristicAI amélioré » : card counting, JSN basé sur la
menace, paiements harm-aware, mode infos publiques `W_FAIR_INFO`), mesuré en
arena **seedée** (`--seed 42`, 300 parties par format 2/3/4 joueurs).

**Ce qui a été essayé et mesuré** (tous sous la barre, détails dans les
`run-meta.json` de chaque run) :

| Levier | Résultat (pooled 2/3/4j vs bot amélioré) |
|---|---|
| Bursts PPO 49k steps ×6 depuis le champion | régression ou tie (19.9–21.1 %) |
| Mix adversaires 30 % / 60 % / 100 % HeuristicAI | pas de gain |
| Reward win-dominant (win +3, shaping ÷3) | tie avec champion (scale-5) |
| Self-play 300k steps avec ligue | 19.6 % (pas de gain) |
| Scale 10M steps, gamma=1.0, init ancien champion | **tie champion : 21.7 % vs 21.8 %** |
| Scale multi-joueurs 2/3/4 | **diverge** (trunc=0.89, stalls 3p/4j) — tuée auto |
| BC depuis le teacher amélioré | 14.8 % pooled, ~10 % de troncations (cycles argmax) |
| DAgger itératif r1→r5 (élève labellisé par le teacher) | 16.6 → 18.1 % pooled, val acc 74.8→83.2 %, cycles 6 %→0 % |
| PPO « Phase C » depuis init DAgger | 19.1 % (r4) / 17.0 % (r5) — PPO ajoute ~+1pp sur init DAgger |
| Fix encodeur démos (discard pile) | bug réel corrigé (`ba2d40d`) mais **pas le plafond** |
| Débit : binaire, rollout parallèle, 12 workers, Rust | plafond matériel M5 ~1500 steps/s (4 P-cores) ; Rust écarté (semaines de double maintenance) |

**Root causes trouvées et corrigées (commits)** : gamma 0.99→1.0 qui discountait
les pertes terminales et enseignait le stall (`dd67d04`) ; bruit de mesure ±10pp
→ arena seedée appariée (`1769384`) ; export du mauvais checkpoint → bar wr
(`8391f0c`) ; skew d'encodage des démos (`ba2d40d`) ; reward qui farm le shaping
(`a8981fd`). Outils ajoutés : eval 2/3/4j, filtres arena, `--save-eval-checkpoints`,
`--mix-player-counts`, cap d'itérations scalé par joueur, protocole stdio binaire,
recorder DAgger + `scripts/dagger-cycle.sh`.

**État au moment de la rédaction de ce plan :**
- **Champion** : `packages/ai/data/ppo-champion.json` = burst6 `ckpt_step24576`,
  **35.3 % 2j / 15.7 % 3j / 14.3 % 4j / 21.8 % pooled** (seedé) — voir
  `packages/ai/data/champion-stats.json`.
- **Scale-6 en cours** (lancé 21:29 UTC, fin ~23:30 UTC) : 10M steps depuis
  l'init de la lignée DAgger (Phase C 1, 19.1 % pooled) + gamma=1.0 + self-play
  0.5 + ancre 100 % bot — combo jamais testé. Verdict automatique à la fin
  (arena seedée + checkpoint shopping + promotion si > 21.8 % pooled).
- **Boucle de bursts autonome** : en pause (plateau 5/5 sur bursts 8–12,
  pooled 19.9–21.1 %).
- **Productisation** : le bot amélioré est jouable dans le lobby du repo de jeu
  en difficulté **« Expert »** (http://localhost:5173) — câblage dans 3 fichiers
  non commités (WIP d'une autre session dans le même arbre).
- **Blocages restants** : représentation (section 1), capacité du modèle,
  divergence du training multi-joueurs (root cause à diagnostiquer), apport
  faible de PPO en petits bursts.

---

## 1. Diagnostic : pourquoi l'architecture actuelle plafonne

Mesures seedées fiables (arena `--seed 42`, 300 parties/format, vs HeuristicAI
amélioré) après 8 leviers testés (bursts PPO, mixes 30/60/100 %, reward
win-dominant, self-play 300k puis 10M steps, BC teacher, fix encodeur,
checkpoint shopping) :

| Policy | 2j | 3j | 4j | pooled |
|---|---|---|---|---|
| Champion (lignée PPO) | 35.3 % | 15.7 % | 14.3 % | 21.8 % |
| Phase C (PPO ← DAgger-r4) | 31.7 % | 14.0 % | 11.7 % | 19.1 % |
| DAgger r1–r5 (BC itératif) | 28–31 % | 9.7–13 % | 8.7–12.7 % | 16.6–18.1 % |
| BC seul | 24.0 % | 10.3 % | 6.3 % | 13.6 % |

Le plafonnement à ~35 % 2j **même à 10M steps** (scale-5 : tie avec le champion,
pas de dépassement) indique que la **classe de policy** plafonne, pas seulement
l'entraînement. Trois limites structurelles de l'architecture actuelle
(`FeatureEncoder` 288 features + `InferNetwork` ln-resmlp v1 + 128 logits globaux) :

1. **Indices d'action globaux arbitraires (0–127).** Le réseau doit deviner
   « l'index k = quelle carte » depuis des features agrégées. Aucune sémantique
   par action.
2. **Cartes écrasées en buckets.** La banque propre = total + count ; les banques
   adverses = total uniquement. **Aveugle aux dénominations au moment de payer**
   alors que l'overpayment est un cadeau direct à l'adversaire
   (`processPayment` transfère les cartes en totalité, pas de monnaie).
   C'est le blocage n°1 mesuré (question utilisateur sur le mix de banque).
3. **Pas de modélisation relationnelle.** Card counting et menaces sont des
   features handmade figées ; pas d'attention sur les cartes/adversaires, donc
   pas de ciblage/kingmaking apprenable — cohérent avec la chute
   35 % → 15 % → 14 % entre formats 2j/3j/4j.

Blocages **déjà levés** (ne pas retravailler) : divergence stall (gamma 0.99→1.0,
commit `dd67d04`), bruit de mesure (arena seedée, `1769384`), export du mauvais
checkpoint (bar wr, `8391f0c`), skew d'encodage des démos (`ba2d40d`), reward
qui farm le shaping (win ×3 / shaping ÷3, `a8981fd`), débit (plafond matériel
M5 ~1500 steps/s atteint ; Rust écarté).

---

## 2. Architecture proposée : scoring par candidates avec embeddings d'entités

### 2.1 Principe

Au lieu de scorer 128 indices globaux abstraits, on **énumère les actions
candidates valides** au point de décision courant (le driver les énumère déjà
pour construire le mask — `contexts.ts` : `paramCandidates`, `payablePool`,
`sortHand`, utilisés aussi par `ActionMapper`) et on **score chaque candidate
avec ses propres features sémantiques** via un réseau partagé.

```
cartes visibles (main, table, banques, discard)
        │  embedding d'entité par carte (32d)
        ▼
  attention / pooling permutation-invariant ──► vecteur « tableau » (64d)
                                                       │
contexte de jeu (phase, montants, tours, sets) ────────┼──► vecteur contexte (64d)
contexte par adversaire (bankTotal, sets, menace) ─────┤         │
                                                       ▼
chaque candidate valide ──► embedding candidate (48d) ──► MLP scorer partagé
 (carte jouée / cible /           (type d'action, carte cible,                  │
  montant / carte payée)           couleur cible, valeur, denom,                  │
                                   location, contexte de set)                     │
                                                       ▼
                                          1 logit par candidate → softmax masqué
                                          → argmax → index primitif (0..127)
```

### 2.2 Spécification des embeddings

**Embedding carte (32d)** — par carte visible :
- type one-hot (5) : property / wildcard / action / rent / money
- couleur one-hot (11) + flags wildcard (multicolor, currentColor)
- valeur normalisée (1) + dénomination one-hot money (7 : 1/2/3/4/5/10 M)
- location one-hot (4) : main / table (set) / banque / discard
- contexte de set (3) : taille du set, set complet ?, maison/hôtel

**Vecteur contexte (64d)** :
- phase one-hot (4), actionsRemaining, turnNumber, playerCount
- pending action : type one-hot (7), amountOwed, amountPaidSoFar, source
- mes sets : progression par couleur (11), complets (1), orphelins
- **par adversaire (×3 slots)** : bankTotal, bankCount, **max billet**,
  nb billets ≥ 5M, sets complets, progression max, handCount, menace
  (sets à 1 carte de complétion)
- tableau agrégé (64d) issu de l'attention sur les embeddings cartes

**Embedding candidate (48d)** :
- type d'action one-hot (play / end-turn / respond-accept / respond-decline /
  pay-card / discard / rearrange-enter / rearrange-move / rearrange-skip / param)
- embedding de la carte cible (32d, réutilisé)
- couleur cible one-hot (11) + montant (1) + flags (DTR, JSN, house/hotel)
- pour les candidates de paiement : **valeur de la carte payée (1)**,
  **overpayment résultant = value − montant restant (1)** ← répare le blocage n°1

**Scorer** : MLP partagé `concat(candidate 48d, contexte 64d) → 3×256 ReLU → 1 logit`.
Softmax sur les candidates valides (mask) → argmax → index primitif.

### 2.3 Point clé : PPO reste inchangé

Les logits par candidate sont **scatterés dans un vecteur 128-d** (logit de
l'index primitif correspondant, −inf ailleurs via le mask). PPO, GAE, la loss
clippée, l'update et le sampling restent **strictement identiques** — seule la
fonction `policy(obs, mask) → logits` change de internals. Le format de poids
passe en v3 (architecture candidate-centric), `load_v2_weights` gère les deux.

---

## 3. Plan de migration

### Phase 0 — Incrémentale (recommandée en premier, 2–3 h)
Tester l'hypothèse « la représentation est le blocage n°1 » sans tout réécrire.

**Liste exacte des ~24 features ajoutées à `FeatureEncoder` (288 → ~312) :**

*Banque propre (10 features) :*
1–7. Count par dénomination (1M, 2M, 3M, 4M, 5M, 10M, autre) — normalisé /3
8–10. Valeurs des 3 plus gros billets propres, triées desc — normalisé /10

*Par adversaire ×3 slots (9 features) :*
11–13. Valeur du plus gros billet adverse — normalisé /10
14–16. Nombre de billets adverses ≥ 5M — normalisé /3
17–19. Nombre de petites coupures adverses (≤ 2M) — normalisé /5

*Contexte de paiement (5 features, actives quand `amountOwed` présent) :*
20. Overpayment minimal réalisable (greedy subset-sum sur les dénominations
    de la banque propre) — normalisé par amountOwed
21. Flag « paiement exact possible depuis la banque » (0/1)
22. Somme des valeurs des candidates de paiement valides — normalisé /20
23. Valeur max parmi les candidates de paiement valides — normalisé /10
24. Valeur min parmi les candidates de paiement valides — normalisé /10

*Modèle :* `InferNetwork` hidden 256 → 512 + 1 bloc résiduel supplémentaire
(arch v2.1). **Invalide les poids actuels** : ré-enregistrer les démos
(2 min) + BC (6 s) + éval seedée. Le champion actuel est conservé comme
baseline v2 pour comparaison appariée.

**Critère de décision :** si le pooled seedé de la lignée DAgger+PPO monte
nettement au-dessus de ~19–21 % → hypothèse représentation confirmée →
Phase 1 justifiée. Sinon → le blocage est ailleurs (capacité, search,
multi-joueurs) et on économise le chantier Phase 1.

### Phase 1 — Candidate-centric complet (1–2 jours)
1. `FeatureEncoder` v3 : embeddings d'entités + contexte (section 2.2).
2. Nouveau format de démos « ragged » : par step, matrice de features
   candidates + offsets (le recorder énumère les candidates via les mêmes
   énumérateurs que le driver). `record.ts` / `record-dagger.ts` mis à jour.
3. `pretrain.py` : loss cross-entropy sur candidates (au lieu de softmax 128).
4. `InferNetwork` v3 + `export_weights.py` v3 + `load_weights.py` (rétro-
   compatible v2 pour relire le champion actuel comme baseline).
5. Worker `episode.ts` : scoring des candidates en TS à l'inférence
   (batché sur les candidates du dp courant).
6. Arena : inchangée côté driving (argmax → index), seul le forward change.
7. Ré-enregistrer démos teacher + rounds DAgger avec le nouveau format,
   ré-entraîner BC + DAgger, puis PPO Phase C à échelle (10M steps).

### Phase 2 — Scale (après Phase 1)
Run 10M+ steps self-play depuis le meilleur init v3, décision sur arena
seedée 2/3/4j comme actuellement.

---

## 4. Impact attendu et risques

| Aspect | Attendu | Risque |
|---|---|---|
| Paiements (overpayment) | Blocage n°1 levé : la valeur de chaque carte payée est embeddée | — |
| Sémantique des actions | Candidates sémantiques au lieu d'indices abstraits | — |
| 3j/4j | Contexte par adversaire + attention → ciblage apprenable | à mesurer |
| Débit inférence | Scorer N candidates/step au lieu d'1 forward → **÷2–3 sur M5 CPU-bound** | à mitiger par batching des candidates dans le worker |
| Poids existants | **Tous invalidés** (arch v3) ; champion actuel conservé comme baseline v2 | re-entraînement complet (pipeline rapide : démos 2 min, BC 6 s) |
| Temps de dev | Phase 0 : 2–3 h ; Phase 1 : 1–2 jours | — |

## 5. Questions ouvertes
- Faut-il scorer les candidates dans le worker (TS) ou renvoyer les features
  à python pour un forward batché ? (trade-off débit vs simplicité)
- Faut-il garder le mask 128 pour PPO (scatter des logits) ou passer PPO en
  « logits par candidate » avec padding ? (recommandation : scatter, PPO intact)
- Faut-il une attention sur les cartes ou un simple pooling Deep Sets au
  départ ? (recommandation : pooling d'abord, attention en v3.1 si besoin)

---

*Prochaine décision : lancer la Phase 0 incrémentale après le verdict de
scale-6 (~23:30 UTC), ou attaquer directement la Phase 1.*
