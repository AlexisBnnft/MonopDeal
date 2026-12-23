# RL Architecture v2 — Python training stack + primitive decision space

Status: approved design (2026-03). Supersedes the TS hand-rolled PPO trainer and the
socket-based Python env. Branch: `feat/python-ppo-stack`.

## 1. Target architecture

```
Python (PyTorch PPO, autograd)          <- ALL training happens here
        |  stdio JSON-lines (one subprocess per env)
        v
Node worker (packages/ai/src/worker/)   <- headless, in-process GameEngine
  - GameEngine (packages/server)        <- single source of truth for rules
  - DecisionDriver (packages/server/src/game/ai/decisions/)
                                        <- single source of truth for actions/masks
  - FeatureEncoder (packages/ai/src/features/)
                                        <- single source of truth for observations
  - RewardTracker                       <- reward shaping, ported from old PPOTrainer
  - opponents: heuristic AIStrategy bots and/or frozen policy (InferNetwork)
        |
        v  export weights JSON (packages/ai/data/best-model.json)
InferNetwork (packages/ai/src/infer/)   <- forward-only TS inference
  - used by the worker (self-play opponents) and by HardAI in live games
  - DriverPolicyStrategy (packages/server/src/game/ai/DriverPolicyStrategy.ts)
    adapts DecisionDriver + InferNetwork to the existing AIStrategy interface
    so live play (BotClient) and training share the exact same code path.
```

Key principles:
- **One** feature encoder (TS), **one** action space (TS), **one** game engine (TS).
  Python never re-implements game logic, features, or action enumeration.
- **No manual backprop anywhere.** Python uses PyTorch autograd. TS only ever does
  forward passes.
- **Training/serving parity**: live HardAI, self-play opponents and the training
  env all use DecisionDriver + FeatureEncoder + the same network math.
- **No baked-in strategic heuristics in the action space.** The policy chooses
  wildcard colors, steal targets, Deal Breaker sets, Forced Deal offers, rent
  colors/targets/DTR usage itself, via small parameter sub-decisions.

## 2. DecisionDriver (keystone)

Location: `packages/server/src/game/ai/decisions/` (new module).
Moves `sortHand`/`cardSortKey` from the old `packages/ai/src/rl/ActionSpace.ts`.

The driver is a state machine over **decision contexts** for one player seat.
It enumerates candidates (each with a global action index), exposes a valid-action
mask, and applies the chosen candidate to the `GameEngine`.

```ts
export const MAX_ACTIONS = 128;

export type DecisionContextKind =
  | 'turn-action' | 'param' | 'payment' | 'discard' | 'respond' | 'rearrange';

export interface DecisionPoint {
  kind: DecisionContextKind;
  paramKind?: string;           // when kind === 'param'
  candidates: { index: number; label: string }[];
  mask: boolean[];              // length MAX_ACTIONS
  // context info for the feature encoder:
  activeCardId?: string;
  amountOwed?: number;
  amountPaidSoFar?: number;
}

export class DecisionDriver {
  constructor(engine: GameEngine, playerId: string);
  /** Current decision point for this seat, or null if the seat has no decision now. */
  current(): DecisionPoint | null;
  /** Apply the candidate with this global action index. Returns { error?: string }. */
  choose(index: number): { error?: string };
}
```

### 2.1 Global action index layout (MAX_ACTIONS = 128)

```
0        end-turn
1..15    play hand slot i (default mode for that card type; parameters are
         collected through `param` contexts BEFORE the engine is committed)
16..30   bank hand slot i as money (opts.asMoney)
31       enter rearrange mode (own turn, only if wildcards on my table)
32..46   param slots (shared by every param context; 15 slots)
47       param cancel (pre-commit param contexts only; pops one chain level)
48..62   payment: pay with payable-pool slot i (15 slots)
63       payment: finish
64..78   discard hand slot i (15 slots)
79       respond: accept / counter a JSN chain with JSN
80       respond: reject with JSN / decline a JSN counter
81       rearrange: skip (exit rearrange mode)
82..96   rearrange: wildcard slot i (wildcards on my table, 15 slots)
97..127  reserved
```

Hand slots are positions in `sortHand(hand)` (deterministic). 15 slots cover the
maximum realistic mid-turn hand (7 + 5 draw + 1 received = 13). Cards beyond
slot 15 are not selectable (known limitation, documented).

### 2.2 Contexts

**`turn-action`** — my turn, `turnPhase === 'action'`, `actionsRemaining > 0`,
no pendingAction, no param chain active. Candidates:
- index 0: end-turn (calls `engine.endTurn`)
- indices 1..15: play hand slot i in its default mode (see 2.3)
- indices 16..30: bank hand slot i as money (non-property cards only)
- index 31: enter rearrange mode (only if I have a wildcard on the table)

A hand slot candidate exists only if at least one full parameter chain for that
card can complete (e.g. a House with no eligible set is not offered).

**`param`** — a play was chosen and needs parameters. The driver holds a chain
(stack) of pending parameter steps; cancel (47) pops one level; when the chain
completes, the driver calls `engine.playCard(playerId, cardId, assembledOpts)`
once. Param kinds (candidates mapped onto slots 32..46 in the stated order):

| paramKind | triggered by | candidates (in order) |
|---|---|---|
| `wildcard-color` | play a property_wildcard | valid colors (wc.colors, or all 10 in PROPERTY_COLORS order) |
| `upgrade-set` | play house/hotel | colors of eligible own sets (house: complete, no house; hotel: complete + house + no hotel; never railroad/utility), PROPERTY_COLORS order |
| `target-opponent` | debt_collector / sly_deal / deal_breaker / forced_deal / wild rent | eligible opponents in player order (sly_deal: has stealable card; deal_breaker: has complete set; forced_deal: has swappable card AND I have an offerable card; debt_collector/wild rent: all) |
| `steal-card` | sly_deal, after target | target's stealable cards (property/wildcard not in a complete set), set order then card order |
| `db-set` | deal_breaker, after target | target's complete set colors, PROPERTY_COLORS order |
| `fd-their-card` | forced_deal, after target | target's swappable cards (not in complete set), set order then card order |
| `fd-my-card` | forced_deal, after their card | my offerable cards (property/wildcard not in my complete sets), set order then card order |
| `rent-color` | play a rent card | colors valid for the card where I have >= 1 property, PROPERTY_COLORS order |
| `rent-target` | wild rent ('all'), after color | all opponents, player order |
| `rent-dtr` | any rent, after color/target | slot 32 = "no DTR", then each double_the_rent card in hand (masked if 1+count > actionsRemaining) |
| `rearrange-color` | rearrange mode, after wildcard slot | valid target colors (wc.colors or all, excluding the wildcard's current set color) |

Default-mode mapping for hand slot plays (index 1..15):
- money -> banked immediately (engine default)
- property -> played to table immediately
- property_wildcard -> chain: [`wildcard-color`]
- pass_go, its_my_birthday -> played immediately
- house, hotel -> chain: [`upgrade-set`]
- debt_collector -> chain: [`target-opponent`]
- sly_deal -> chain: [`target-opponent`, `steal-card`]
- deal_breaker -> chain: [`target-opponent`, `db-set`]
- forced_deal -> chain: [`target-opponent`, `fd-their-card`, `fd-my-card`]
- rent (2-color) -> chain: [`rent-color`, `rent-dtr`]
- rent wild ('all') -> chain: [`rent-color`, `rent-target`, `rent-dtr`]
- just_say_no, double_the_rent -> not playable in default mode (bank only)

**`payment`** — I accepted a rent/debt_collector/its_my_birthday pendingAction
and must pay. Payable pool = my bank cards + my table property cards, sorted
deterministically (type order money/property/wildcard/action/rent, then value,
then id), 15 slots (48..62). Each choose pays one card (driver accumulates).
Finish (63) is masked unless `paidSoFar >= amountOwed` or the pool is empty.
On finish (or pool exhaustion) the driver calls
`engine.respond(playerId, true, selectedIds)`. Overpayment is allowed.

**`respond`** — I am a target of a pendingAction I have not answered, or a JSN
chain awaits my counter. Candidates: 79 accept (for payment-type pendings this
transitions to `payment`; for steal-types it calls `engine.respond(id, true)`
immediately), 80 reject (masked unless I hold a Just Say No; for JSN-chain
counters 79 = play JSN, 80 = decline, 79 masked unless I hold a JSN).

**`discard`** — my turn, `turnPhase === 'discard'`. Slots 64..78 = hand slots.
Each choose calls `engine.discard(playerId, [cardId])` immediately (the engine
supports partial discards and advances the turn itself when hand <= 7).

**`rearrange`** — rearrange mode active (entered via index 31, own turn only,
free). Slots 82..96 = my table wildcards (set order then card order), 81 = skip
(exit mode). Choosing a wildcard opens a `rearrange-color` param; on color
choice the driver calls `engine.rearrange(playerId, cardId, color)` and returns
to the `rearrange` context (multiple rearranges allowed until skip).

### 2.3 Priority order in `current()`

1. JSN chain awaiting me -> `respond`
2. pendingAction targeting me, unanswered -> `respond`
3. active param chain -> `param`
4. payment in progress -> `payment`
5. my turn, phase 'discard' -> `discard`
6. rearrange mode active -> `rearrange`
7. my turn, phase 'action', actionsRemaining > 0 -> `turn-action`
8. otherwise null

Note: drawing is automatic in the engine (`autoDrawCurrentPlayer` on
`advanceTurn`); the initial 'draw' phase is kicked off by one
`engine.draw(currentId)` call from the episode runner, not a decision.

## 3. FeatureEncoder extension

Move `packages/ai/src/rl/FeatureEncoder.ts` to `packages/ai/src/features/FeatureEncoder.ts`.
Keep the existing 256-dim layout untouched (188 base + 60 per-slot + 8 padding)
and append 32 dims -> **FEATURE_SIZE = 288**:

```
256..263  one-hot of DecisionContextKind (8 kinds, order as in 2.1 type union)
264..278  one-hot of active hand slot (15) — the card a param chain is about
279..287  scalars: amountOwed/10, amountPaidSoFar/10, actionsRemaining/3,
          handSize/15, paramChainDepth/4, + 3 reserved zeros
```

`encodeState(state, hand, myId, decisionInfo?)` where
`decisionInfo = { kind, activeCardId?, amountOwed?, amountPaidSoFar? }`.
The old `PaymentContext` parameter is replaced by this. Python never sees raw
state — only the 288-float vector produced here.

## 4. Network architecture (must match exactly on both sides)

Name: `ln-resmlp-v1`. Input 288, MAX_ACTIONS 128.

```
h1 = ReLU(LayerNorm(Linear(288 -> 512)))            # LN eps = 1e-5, affine
h2 = ReLU(LayerNorm(Linear(512 -> 512)))
h3 = ReLU(LayerNorm(Linear(512 -> 512) + h1))       # residual from h1, pre-LN
logits = Linear(512 -> 128)(h3)
logits[mask == false] = -1e9
logprobs = log_softmax(logits)
value = Linear(128 -> 1)(ReLU(Linear(512 -> 128)(h3)))
```

- **No probability floor at inference** (the old PROB_FLOOR=0.05 skew is removed).
- TS `InferNetwork.forward(input: Float32Array, mask: boolean[])` returns
  `{ probs, value, logits }`; plus `sampleAction(probs)` and argmax helper.
- Weight JSON format (`packages/ai/data/best-model.json`, new format):

```json
{
  "format": "monopdeal-ppo-v2",
  "arch": "ln-resmlp-v1",
  "algorithm": "ppo-torch",
  "featureSize": 288,
  "maxActions": 128,
  "checkpointId": "...",
  "trainedAt": "ISO date",
  "weights": {
    "w1": [...], "b1": [...],   // 288*512, 512   (w1[i*512+j] = in i -> hidden j)
    "ln1g": [...], "ln1b": [...],
    "w2": [...], "b2": [...],   // 512*512
    "ln2g": [...], "ln2b": [...],
    "w3": [...], "b3": [...],   // 512*512
    "ln3g": [...], "ln3b": [...],
    "wp": [...], "bp": [...],   // 512*128 (wp[i*128+j]), 128
    "wv1": [...], "bv1": [...], // 512*128, 128
    "wv2": [...], "bv2": [...]  // 128, 1
  }
}
```

- **Parity test (acceptance criterion)**: a fixed seeded input + mask run through
  the PyTorch model and the TS InferNetwork must agree within max abs diff 1e-4
  on probs and value. Script: `packages/python-rl/scripts/check_parity.py`
  (dumps input/output JSON; a small TS script `packages/ai/src/infer/parity-check.ts`
  run with `npx -y tsx` compares).

## 5. Worker stdio protocol (wave 2)

Bundle with esbuild (like old `scripts/train.sh`): `packages/ai/dist/worker.mjs`.
One subprocess per env, JSON lines on stdin/stdout.

Python -> Node:
- `{"cmd":"reset","seed":int,"playerCount":int,"opponents":[{"kind":"random"|"easy"|"medium"|"aggressive"|"hoarder"},{"kind":"policy","weightsPath":"/abs/path.json"}]}`
  Agent seat is player 0. Worker runs until the agent's first decision point or episode end.
- `{"cmd":"step","action":int}` — apply at the current decision point, then run
  everything until the agent's next decision point or episode end.
- `{"cmd":"close"}`

Node -> Python:
- `{"type":"obs","obs":[288 floats],"mask":[128 bools],"reward":float,"done":bool,"info":{"context":string,"winner":bool|null,"turns":int,"truncated":bool}}`
- `{"type":"error","message":string}`

Reward shaping (port from old `PPOTrainer.playOneGame`, accumulate between agent
decisions, agent-caused events only): win +1 / lose -1, complete set +0.15,
property played +0.02, rent collected +0.05, action played +0.03, unused action
-0.01 each at end of turn, JSN block +0.10, DTR combo +0.08, terminal
opponent-relative +0.1 * max(0, myFinalSets - bestOppFinalSets).
Episode ends on winnerId (done, info.winner) or 3000 driver iterations
(done, info.truncated=true).

Opponent driving inside the worker:
- heuristic seats: existing AIStrategy implementations, driven like the old
  `Simulator.ts` (JSN-chain counters auto-declined — known simplification,
  same as the old simulator).
- `policy` seats: DecisionDriver + InferNetwork (argmax), weights loaded from
  `weightsPath` (self-play league).

## 6. Python package (packages/python-rl, full rewrite)

Delete: `env.py`, `socket_client.py`, `action_mapper.py`, `feature_encoder.py`,
`constants.py`, old `scripts/*`. Keep `.venv` (uv, python 3.12, torch CPU,
gymnasium, numpy — already installed).

New files:
- `monopdeal_rl/worker_env.py` — gym.Env over the stdio bridge.
  `observation_space = Box(288)`, `action_space = Discrete(128)`,
  `action_masks()` returns the last mask. Persistent subprocess across episodes.
- `monopdeal_rl/model.py` — `TorchPolicy(nn.Module)` implementing section 4
  exactly (used by training AND by `export_weights.py`).
- `monopdeal_rl/ppo.py` — hand-rolled PPO with autograd: rollout collection,
  GAE (gamma 0.99, lambda 0.95), advantage normalization, 4 minibatch epochs,
  clipped surrogate (eps 0.2), value coeff 0.5, entropy coeff schedule
  0.05 -> 0.035, grad norm clip 0.5, Adam lr 3e-4. Masked categorical sampling.
  (Hand-rolled rather than SB3 so the architecture matches section 4 exactly.)
- `monopdeal_rl/export_weights.py` — state_dict -> section 4 JSON format.
- `scripts/train.py` — CLI: `--timesteps`, `--stage` (curriculum), `--self-play`,
  `--resume`, `--export-best`. Curriculum stages mirror the old TS train.ts
  (Random -> Easy -> Medium -> Aggressive/Hoarder mix, promotion on rolling
  2-player win rate). Self-play: league of frozen checkpoints passed to workers
  as `{"kind":"policy","weightsPath":...}` opponents. `--export-best` evaluates
  against heuristic opponents and exports the best checkpoint to
  `packages/ai/data/best-model.json`.
- `scripts/check_parity.py` — see section 4.
- `pyproject.toml` updated (torch, gymnasium, numpy; python >= 3.12).

## 7. Live play integration

- `packages/server/src/game/ai/DriverPolicyStrategy.ts` (new): implements the
  existing `AIStrategy` interface by running DecisionDriver + InferNetwork
  internally (argmax), resolving whole param chains inside one
  `chooseAction`/`chooseResponse`/`chooseDiscard` call. BotClient unchanged.
- `HardAI.ts` rewritten: loads `packages/ai/data/best-model.json` (v2 format)
  into InferNetwork + DriverPolicyStrategy; falls back to MediumAI with a
  **loud** log line when the model is missing/invalid.
- Old `PPOStrategy`/`RLStrategy` deleted.

## 8. Legacy removal (at integration)

Delete from `packages/ai/src`: `rl/PPOTrainer.ts`, `rl/Trainer.ts`,
`rl/PolicyNetwork.ts`, `rl/RLStrategy.ts`, `rl/PPOStrategy.ts`,
`rl/PPONetwork.ts` (manual backprop — replaced by PyTorch), `rl/ActionSpace.ts`
(replaced by decisions/), `rl/game-worker.ts`, `rl/game-worker-bootstrap.mjs`,
`train.ts`, `EloArena.ts`, `EloTracker.ts`, `generate-graphs.ts`,
`quick-eval.ts`, `run-arena.ts`, `Simulator.ts` (replaced by the worker episode
runner). Git history preserves everything. `scripts/train.sh` replaced by the
Python training entry point.

## 9. Evaluation

`packages/ai/src/eval-arena.ts` (new): loads best-model.json via
InferNetwork + DriverPolicyStrategy, plays N games (default 500) against each
heuristic (Random/Easy/Medium/Aggressive/Hoarder) in 2-player and 4-player
settings, in-process via the worker's episode runner, reports win rates with
Wilson 95% confidence intervals. This replaces the old self-referential Elo
tracker as the source of truth for model strength.

## 10. Engine tests + CI

- vitest suite in `packages/server/test/` covering: deck composition, auto-draw
  (2 cards, 5 if empty), 3 actions/turn, hand limit 7 + partial discards,
  banking rules, property sets + rent values, house/hotel rules, wildcards
  (2-color + multicolor restrictions), every action card, JSN chains with
  counters, minimum payment enforcement, rearrange, win condition (3 complete
  sets).
- `.github/workflows/ci.yml`: node 22, `npm install`, `npm run build`,
  `npm test` on push/PR.
