# Handoff campagne RL MonopDeal — état consolidé (2026-12-20 ~22:05 UTC)

> Document de passation. La session qui a mené la campagne est en fin de
> contexte ; l'utilisateur a confié la suite à un autre agent. Ce fichier
> consolide l'état pour que la reprise se fasse sans rien casser.
> Historique chiffré détaillé : voir les `run-meta.json` / `train-log.txt`
> de chaque run sous `packages/python-rl/data/checkpoints/` et
> `packages/ai/data/champion-stats.json`.

---

## ADDENDUM 2026-12-20 ~22:40 UTC — session architecture v3 (prioritaire sur les sections 2/4/8 ci-dessous)

**Phase 1 candidate-centric du plan arch v3 est IMPLÉMENTÉE et MESURÉE.**
Spec : `docs/architecture-v3.md`. Résultats : `packages/ai/data/v3-dagger-stats.json`.
Tout le travail v3 est **NON commité** (20 fichiers modifiés + nouveaux dans ce repo).

- Nouvelle lignée de policies **au-dessus du champion**, sans aucun PPO
  (arena seedée 42, 300 parties/format vs HeuristicAI, protocole validé par
  re-run du champion = 21.8 % pooled identique) :
  - v3 BC seul : 17.9 % pooled (v2 BC seul : 13.6 %)
  - v3 DAgger r1 : 21.8 % (tie champion) · **r2 : 23.7 %** · **r3 : 23.6 %**
    (champion v2 : 21.8 %) — r2/r3 **battent le champion**.
  - Inits : `packages/ai/data/v3-bc-init.json`, `v3-dagger-r1/r2/r3-init.json`.
  - Démos : `packages/ai/data/demos-v3` + `demos-v3-dagger-r1..r3`.
- Outils v3 ajoutés : `record.ts`/`record-dagger.ts --format v3`,
  `scripts/concat-demos-v3.py` (concat ragged — le `cat` v2 de dagger-cycle.sh
  ne marche PAS en v3, offsets à re-baser), `pretrain.py --arch v3`,
  `train.py --arch v3`, `scripts/smoke_test_v3.py`, `scripts/test_v3.py`,
  `check_parity.py --arch v3` (parité TS/Python PASS 1.5e-8).
- **Scale-6 a DIVERGÉ** (tué auto à 2.23M/10M, trunc=0.63) — verdict dans
  `packages/python-rl/data/checkpoints/ppo-scale-6/run-meta.json` : init
  phaseC1 + ligue self-play amplifient le stall. Leçon pour la suite :
  init DAgger BC pur, self-play prudent.
- Prochaine étape proposée (décision utilisateur en attente) : burst PPO v3
  court depuis `v3-dagger-r2-init.json` (ancre 100 % bot, gamma=1.0, pas de
  self-play au départ) pour valider la dynamique PPO sur v3, puis scale si
  sain. `DriverPolicyStrategy` (jeu live) volontairement NON cablé v3.
- Piège connu : les scripts Python chargent `model.py` par chemin de fichier
  → instances de module doubles ; le dispatch v2/v3 est duck-typé
  (hasattr), ne pas réintroduire de isinstance.
- Smoke test v2 (`scripts/smoke_test.py`) : 1 check flaky préexistant
  (« value loss decreases across epochs »), vérifié identique sur code
  d'origine — ne pas chercher de régression v3 là-dedans.

---

## 1. Champion actuel (meilleure policy mesurée)

- Fichier : `packages/ai/data/ppo-champion.json` = burst6 `evals/ckpt_step24576.json`
- Mesure **seedée** (arena `--seed 42`, 300 parties/format, vs HeuristicAI
  **amélioré**) : **2j 35.3 % / 3j 15.7 % / 4j 14.3 % / pooled 21.8 %**
- Stats : `packages/ai/data/champion-stats.json`

## 2. Paysage mesuré (seedé) vs HeuristicAI amélioré — pooled 2/3/4j

| Policy | pooled |
|---|---|
| Champion (lignée PPO old-teacher) | **21.8 %** |
| Scale-5 best checkpoints (10M steps, gamma=1.0) | 20.0–21.7 % (tie champion) |
| Phase C 1 (PPO ← DAgger-r4) | 19.1 % |
| DAgger r4 / r5 / r3 / r2 / r1 (BC itératif) | 18.1 / 17.7 / 17.6 / 17.3 / 16.6 % |
| Phase C 2 (PPO ← DAgger-r5) | 17.0 % |
| BC encodeur corrigé / skewed | 13.6 % / 14.8 % |
| Bursts 8–12 (boucle autonome) | 19.9–21.1 % |

Le bot amélioré gagne ~65–80 % de ses matchs contre toutes ces policies.

## 3. Root causes trouvées et fixes commités

- **gamma 0.99 → 1.0** (`dd67d04`, *non signé*) : le discounting des pertes
  terminales dans les épisodes longs enseignait le stall — cause racine de
  toutes les divergences stall de la campagne.
- **Arena seedée** (`1769384`) : le bruit de mesure non seedé était ±10pp à
  100 parties, aussi grand que les écarts chassés.
- **Export sur bar wr** (`8391f0c`) + `--save-eval-checkpoints` : l'export
  overall choisissait le mauvais checkpoint.
- **Reward win-dominant** (`a8981fd`) : win +3 / lose −3, shaping ÷3 (le
  shaping ≈ bonus de victoire farmé au lieu de gagner).
- **Fix encodeur démos** (`ba2d40d`) : discard pile passé à encodeState.
  Nuance : c'était intentionnel côté record.ts pour matcher
  DriverPolicyStrategy (live-play) ; le fix aligne sur la stack RL
  (worker/arena). Paired eval : pas de gain de win rate, moins de truncations.
- **Cap d'itérations scalé par playerCount** (`8d70fb0`) + rollout parallèle
  (bench : aucun gain de débit — goulot = CPU des workers, M5 4 P-cores).

## 4. Outils ajoutés (tous commités)

- Arena : `--seed`, `--opponents`, `--settings`, eval set 2/3/4j
- train.py : `--mix-player-counts`, `--save-eval-checkpoints`, export bar wr
- DAgger : `packages/ai/src/distill/record-dagger.ts`,
  `ActionMapper.label()` (mapAction.ts), `scripts/dagger-cycle.sh N`
- Protocole stdio binaire v2 (`stdio.ts` + `worker_env.py`, auto-détect JSON
  legacy pour le selftest TS)
- Plan d'architecture : `docs/plan-architecture-v3.md` (commits `9407ea5`,
  `124e1b3`) — **dernière modif NON commitée** : liste détaillée des ~24
  features de la Phase 0 dans la section Phase 0.

## 5. Modifications NON commitées à connaître

1. **Repo RL** : `docs/plan-architecture-v3.md` — ajout de la liste détaillée
   des ~24 features Phase 0 (section Phase 0), non commité.
2. **Repo de jeu** (`/Users/come.ozanne/.paradev/worktrees/sidequests/familiar-repo-154dbb5f/MonopDeal`)
   : câblage lobby « Expert » (HeuristicAI amélioré) dans
   `packages/shared/src/index.ts` (AIDifficulty + 'heuristic', ~ligne 200),
   `packages/server/src/game/ai/BotManager.ts` (case 'heuristic'),
   `packages/client/src/pages/Lobby.tsx` (option "Expert"). WIP d'une autre
   session présent dans le même arbre (client + revert règle 6.1 dans
   GameEngine.ts) — ne pas écraser. 2 tests auto-draw obsolètes échouent
   (WIP autre session, pas liés au câblage).

## 6. Commits NON SIGNÉS (Secretive injoignable pendant l'absence utilisateur)

- `dd67d04` — gamma 0.99 → 1.0 (root cause stall)
- `4ce641d` — protocole stdio binaire v2

## 7. État machine à la passation

- Aucun `train.py` / recorder en cours ; **aucun cron programmé** (toutes les
  boucles annulées ou pausées ; `burst-loop-state.json` = `status: "paused"`,
  plateau 5/5 bursts 8–12).
- Processus visibles mais **attribution incertaine** (ne pas tuer sans
  vérifier) : PID 3009 `caffeinate -i -m`, PID 32631 `Python -m http.server`
  (peut être le dashboard :8765 ou un process d'une autre session).
- Dashboard runs : `http://127.0.0.1:8765/index.html` ; lobby de jeu :
  `http://localhost:5173` (difficulté « Expert »).

## 8. Leviers non épuisés (pour la suite)

1. **Scale réel 2j pur** (10M+ steps self-play) depuis le champion ou un init
   DAgger — scale-5 (10M, init ancien champion) a seulement *tie* le champion.
2. **DAgger rounds 6+** : `./scripts/dagger-cycle.sh N` après recording
   (`record-dagger.ts --games 750 --out ... --student <meilleur policy>`) ;
   val acc 74.8 → 83.2 % sur r0–r5, pooled BC 13.6 → 18.1 %.
3. **Phase 0 du plan arch v3** (~24 features banques + MLP élargi, 2–3 h,
   invalide les poids — pipeline de ré-entraînement rapide : démos 2 min,
   BC 6 s).
4. **Phase 1 candidate-centric** (1–2 jours) si la Phase 0 confirme
   l'hypothèse représentation.
5. **Search/lookahead à l'inférence** (nécessite snapshot/restore du
   GameEngine — gros chantier).
6. **Multi-joueurs 2/3/4** : diverge (stalls 3p/4j, trunc=0.89) — root cause
   à diagnostiquer (parties heuristique-contre-heuristique longues + cycles
   de policy non détectés dans le worker en rollout samplé).
