# Chess model research log

Goal: train our own chess model from public game data, continuously improve it, and track progress.
Style target: **aggressive, gambit-leaning, risk-taking**.

## Ground rules
- Clean-room: no reading the source code of any open-source chess engine. Design comes from general ML
  and chess knowledge. `python-chess` is used only as a rules library (move generation, PGN parsing).
- Training data: human games only (Lichess Elite Database, Lichess monthly dumps). No engine evaluations
  as labels.
- Compute budget: 70% of the 406.89 compute units on 2026-11-28 = **284.8 units**; guard stops project
  sessions (`cx-*`) when the balance reaches **122.1**.

## Hardware (measured 2026-11-28)
| GPU | units/h | 6M model | 38M model | positions per unit (6M) |
|---|---|---|---|---|
| T4 | ~1.2 | – | – | – |
| L4 (24 GB, 12 vCPU) | 2.33 | 5.5k pos/s | 1.6k pos/s | 8.4M |
| A100 40 GB (12 vCPU, 83 GB RAM) | 8.16 | 26k pos/s | 7.8k pos/s | 11.5M |
| H100 | not available on this account | | | |

A100 is cheaper per position trained, so training runs use A100.

## Data
- Lichess per-IP download cap is ~10 MB/s (also from Colab), so full monthly dumps (30 GB) are slow.
- Lichess Elite Database (2400+ vs 2200+, no bullet): ~280k games/month, ~22M positions/month, 80 MB zip.
  Used as the core dataset: 24 months, 2023-12 → 2025-11, processed on the training VM.
- Lichess monthly dumps 2026-09/10, filtered locally (blitz+, both ≥2000, or gambit opening with both ≥1800):
  gambit-rich second source, uploaded later.
- Eval: 3,878 Lichess puzzles stratified over ratings 600–3000 (`data/puzzles_eval.json`).

## Design
- Input: 64 square tokens from the side-to-move's view (board mirrored for black), plus castling rights,
  en passant file and halfmove clock.
- Network: pre-LN transformer over squares. Policy = bilinear attention from-square × to-square (4096)
  + 72 underpromotion logits. Value = win/draw/loss.
- Style is built into training: policy loss is weighted by outcome (win 1.0, draw 0.6, loss 0.4), by mover
  rating, ×1.5 for gambit openings (first 20 moves), ×2 for material sacrifices in games the sacrificer
  didn't lose. Value head stays unweighted, so it remains calibrated; risk appetite is applied in search
  (draw contempt, lower penalty on losses).
- Metrics: validation move-prediction accuracy, value loss, **puzzle Elo** (puzzle rating solved 50% of
  the time with the model's move choice alone, no search), and later match results and style stats.

## Plan (budget 284.8 units ≈ 35 A100-hours)
1. **r1-small** (~8 units): pipeline check and baseline curve, small model, 82M positions.
2. **Ablations** (~8 units): three 24.6M-position runs with identical schedules. a-base (style weights),
   a-plain (no style weights: what does the style cost in puzzle strength?), a-bias (style + learned
   attention bias per square pair, giving the net the board's geometry directly).
3. **Matches** (~5 units): search vs no search, aggressive vs neutral search utility, styled vs plain
   model. Measures strength (Elo difference) and style (sacrifices, early material deficits, draws).
4. **r2-main** (~150 units): the best configuration at 38M+ parameters for ~450M positions.
5. **Gambit fine-tune + final matches** (~40 units): fine-tune on gambit-rich Lichess games, compare
   style and strength, keep the best. ~30 units reserve.

## Runs
| run | model | data | positions | puzzle Elo | val top-1 | notes |
|---|---|---|---|---|---|---|
| r1-small | d256 L8 (6.3M) | Elite | 82M | 1,725 | 55.8% | baseline, 40k steps, lr 8e-4 cosine |
| a-base | d256 L8 | Elite | 24.6M | 1,460 | 52.0% | ablation reference, style weights on |
| a-plain | d256 L8 | Elite | 24.6M | 1,445 | 52.5% | style weights off |
| a-bias | d256 L8 + attn bias | Elite | 24.6M | **1,485** | 52.2% | style on + learned square-pair attention bias; led at all 4 evals |
| r2-main | d512 L12 + attn bias (38M) | Elite | 236M (shortened) | **1,975** | **58.8%** | half-strength style weights (draw 0.8, loss 0.6, gambit 1.2, sac 1.3); cool-down 150k→230k |
| ft-gambit | r2 final, fine-tuned | 217M gambit-rich Lichess + 4 Elite months | 61M | | | full style weights (draw 0.6, loss 0.4, gambit 2.0, sac 2.5), lr 1e-4 → 2e-5; in progress |

## r1-small vs Stockfish 16 (opponent only, UCI_LimitStrength, 0.1 s/move, 100 games per rung)
| r1 setting | opponent | score | Elo diff (95% CI) | draws | games won by mate |
|---|---|---|---|---|---|
| no search | SF 1320 | 87.5% | +338 (+260, +456) | 9% | 83% |
| no search | SF 1700 | 66.5% | +119 (+62, +182) | 29% | 52% |
| no search | SF 2100 | 42.0% | −56 (−116, +1) | 28% | 28% |
| 96 sims, aggressive | SF 1700 | 99.5% | +919 | 1% | 99% |
| 96 sims, aggressive | SF 2100 | 92.0% | +424 (+337, +578) | 8% | 88% |
| 96 sims, aggressive | SF 2500 | 67.5% | +126 (+74, +186) | 37% | 49% |

Reading: instinct alone ≈ 2,050 on the UCI_Elo scale; with a small 96-simulation search ≈ 2,600. The implied
rating rises with the rung (limiter calibrated for longer games), so the rung nearest 50% is the estimate.
Sacrifice counts against weakened Stockfish mostly count its blunders; compare style only between our own settings.

## Ablation findings (2026-11-28)
- **Attention bias**: +25 to +40 puzzle Elo at every eval for ~2% throughput. Adopted.
- **Style weights do change play** (styled a-base vs plain a-plain, same search, 200 games each):

| search | styled score | Elo (95% CI) | sacrifices/game styled vs plain | early deficit styled vs plain |
|---|---|---|---|---|
| none | 41.5% | −59 (−96, −23) | 0.76 vs 0.47 | 31% vs 25% |
| 64 sims | 43.2% | −47 (−84, −10) | 0.75 vs 0.56 | 31.5% vs 28% |

  Full-strength style costs ~50 Elo while puzzle Elo is unchanged: the risk shows in games, not tactics.
  Decision: r2 trains with half-strength style weights; aggression is then dialled with cheap style fine-tunes
  (gambit-rich Lichess games, sacrifice weighting) and the search utility, each measured in matches.
- **Search utility alone** (aggressive vs neutral, same r1 net): +27 (−20, +76), early deficits 34% vs 28%.
  Free style, no measurable cost.

## r2-main progress
| step | positions | puzzle Elo | val top-1 | value CE |
|---|---|---|---|---|
| 15k | 15M | 1,380 | 49.0% | 0.904 |
| 30k | 31M | 1,510 | 52.3% | 0.887 |
| 45k | 46M | 1,620 | 53.7% | 0.878 |
| 60k | 61M | 1,720 | 54.5% | 0.873 |
| 75k | 77M | 1,710 | 54.9% | 0.874 |
| 90k | 92M | 1,715 | 54.8% | 0.874 |
| 105k | 108M | 1,795 | 55.4% | 0.868 |
| 120k | 123M | 1,760 | 55.7% | 0.868 |
| 135k | 138M | 1,805 | 56.2% | 0.861 |
| 150k | 154M | 1,840 | 56.1% | 0.865 |
| 165k (cool-down) | 169M | 1,845 | 56.6% | 0.863 |
| 180k | 184M | 1,865 | 56.8% | 0.858 |
| 195k | 200M | 1,910 | 57.5% | 0.852 |
| 210k | 215M | 1,955 | 58.3% | 0.849 |
| 225k | 230M | 1,965 | 58.7% | 0.844 |
| **230k (final)** | 236M | **1,975** | **58.8%** | 0.844 |

The cool-down (lr 3.0e-4 → 2e-5 over 80k steps) added +135 puzzle Elo and +2.7 points of top-1, more than the previous
75k steps at high lr (+120 from 75k to 150k). Finished 2026-11-28 21:15 UTC.

At 61M positions r2 already matches r1-small's final puzzle Elo (r1 needed 82M), and the curve is still rising ~100 per 15k steps.
Throughput ~8.2k pos/s on the A100, so the full 440k steps take ~15 h (ETA ~04:00 UTC 2026-11-29).

r2 @ 60k vs Stockfish 16 (50 openings × both colours):
| r2 setting | opponent | score | Elo diff (95% CI) | draws | sacrifices/game |
|---|---|---|---|---|---|
| no search | SF 2100 | 39.0% | −78 (−139, −21) | 28% | 0.75 |
| no search | SF 2500 | 23.0% | −210 (−279, −153) | 30% | 1.14 |
| 96 sims, aggressive | SF 2500 | 65.5% | +111 (+57, +172) | 33% | 0.71 |
| 96 sims, aggressive | SF 2900 | 23.5% | −205 (−259, −159) | 45% | 1.25 |
| aggressive vs neutral search (same net) | – | 52.0% | +14 (−38, +66) | 42% | 0.70 vs 0.94 |

At 60k r2 plays at r1-small's level both with and without search (≈2,050 instinct, ≈2,600 with 96 sims); the bigger net
has not turned its lower loss into game strength yet. Step 75k: puzzle Elo 1,710 (flat), top-1 54.9% (still rising).

r2 @ 120k vs Stockfish 16 (same setup):
| r2 setting | opponent | score | Elo diff (95% CI) | draws | sacrifices/game |
|---|---|---|---|---|---|
| no search | SF 2100 | 49.0% | −7 (−66, +52) | 26% | 0.84 |
| no search | SF 2500 | 25.5% | −186 (−248, −134) | 37% | 1.15 |
| 96 sims, aggressive | SF 2500 | 74.5% | +186 (+133, +249) | 35% | 0.47 |
| 96 sims, aggressive | SF 2900 | 22.0% | −220 (−278, −171) | 40% | 1.32 |
| aggressive vs neutral search (same net) | – | 46.0% | −28 (−77, +20) | 50% | 0.54 vs 0.49 |

From 60k to 120k: instinct +70 vs SF 2100 (now ≈2,100, past r1), search +75 vs SF 2500 (≈2,650). Game strength has
started to follow the lower loss. The aggressive search utility gives no measurable style or strength change with r2
(two matches: +14, −28), so risk-taking has to come from the network itself: gambit/sacrifice fine-tunes after r2.

## Decision 2026-11-28 ~18:20 UTC: shorten r2
The remaining 290k steps would cost ~88 units for an estimated ~+100 Elo, mostly re-reading the same 372M positions.
Cheaper Elo is available from search depth (96 → 400+ simulations) and from fresh data (217M gambit-rich Lichess
positions, 42 unused Elite months). So r2 resumes from its step-150k checkpoint with a cool-down: a half-cosine from the
current lr (3.0e-4) to the floor (2e-5) over 80k steps, ending at step 230k (~236M positions, ~3 h, ~25 units).
`train.py` gained `--cosine-steps` (original horizon) and `--decay-start` for this. Saved ~60 units go to fresh-data /
gambit fine-tunes and search tuning.

## Search depth (r2 @ 120k vs SF 2900, 100 games each)
| simulations/move | score | Elo diff (95% CI) | draws | sacrifices/game | match time |
|---|---|---|---|---|---|
| 96 | 22.0% | −220 (−278, −171) | 40% | 1.32 | 10 min |
| 400 | 45.0% | −35 (−77, +7) | 62% | 0.75 | 37 min |

4× the search is worth ~+185 Elo: r2 @ 120k with 400 sims ≈ 2,850 on this scale. It also makes play far more solid
(62% draws, fewer sacrifices) — the opposite of the style target, so the gambit fine-tune and draw contempt matter more
at high search depth.

## Phase 5: gambit fine-tune (started 2026-11-28 21:18 UTC)
- **ft-gambit**: initialised from r2 final; data = the two gambit-rich Lichess months (2026-09/10, 217M positions, blitz+ with
  both players ≥2000, or a gambit opening with both ≥1800) mixed with 4 Elite months (2025-07..10) so quality doesn't drop.
  Full-strength style weights plus extra gambit/sacrifice weight (draw 0.6, loss 0.4, gambit 2.0, sac 2.5). lr 1e-4 with
  1k warmup, cosine to 2e-5 over 60k steps (61M positions, ~2.3 h, ~19 units).
- In parallel, the **final r2 ladder**: no search vs SF 2100/2500, and 400-sim search vs SF 2900 with the aggressive utility
  (loss weight 0.8, draw −0.15) and a new **reckless** utility (loss weight 0.6, draw −0.4) to test whether strong draw
  contempt brings back risk-taking at high search depth.
- First result: r2 final without search beats SF 2100 68.0% (+131, CI +73..+197); r2 @120k scored 49%. Instinct ≈ 2,230.
- r2 final without search vs SF 2500: 32.5% (−127, CI −181..−78); r2 @120k scored 25.5% (−186). +60 at the 2500 rung.

## Decision 2026-11-28 ~22:45 UTC: Elo-first queue (no self-play)
Self-play is not worth it at this budget: our batched Python search runs at roughly 1–5k network evaluations per second,
so 40 units buy ~2–5k self-play games (0.2–0.5M positions), while the same units buy ~150M fresh human positions.
Queued, in order of expected Elo per unit:
1. **r3** (queued after ft-gambit, ~68 units): r2 final continued on 42 Elite months r2 never saw (2020-06 → 2023-11,
   processed on the VM into `data/shards_r3`, newest first, starting when the ladder finishes so Stockfish isn't starved of
   CPU). lr re-warmed to 2e-4, cosine to 2e-5 over 240k steps (246M fresh positions, ~8.3 h). Same model, half-strength
   style weights.
2. **Search tuning** (net vs net, 200 games each at 160 sims, robust to CPU load): tree reuse between moves, c_puct
   1.0 / 2.5 vs 1.5, first-play value −0.5 vs −0.2. Winners become the defaults for the final matches.
3. **Final**: best search settings at 400–800 simulations on r3, then a short style fine-tune if it costs little Elo.
- Checkpoint averaging tested and dropped: r2 ckpt 210k + 230k averaged gives puzzle Elo 1,975 (= final), solve 58.97% vs
  58.79%. The cool-down already did what averaging would.
- Tree reuse implemented (`search(..., roots=...)`, `match.py --reuse-a/b`), plus `--cpuct-a/b` and `--fpu-a/b`.
- **r2 final, 400 sims aggressive vs SF 2900: 64.5% (+104, CI +58..+153)**, 51% draws, 0.65 sacrifices/game, 39 min.
  r2 @120k scored 45% (−35) in the same match, so training 120k → final added ~+140 Elo at 400 sims. ≈ 3,000 on this scale.
- ft-gambit early evals (policy only, Elite val set): puzzle Elo 1,895 @10k, 1,910 @20k (r2 final 1,975), top-1 57.5%
  (58.8%). The gambit data costs puzzle accuracy while the lr is high; check after its cool-down and in matches.
- (Clock note: decision times above marked ~22:45 are really ~22:15 UTC.)

## Draw contempt at 400 sims (r2 final vs SF 2900, 100 games each)
| search utility | score | Elo (95% CI) | draws | wins / losses | sacrifices/game | early deficit |
|---|---|---|---|---|---|---|
| aggressive (loss 0.8, draw −0.15) | 64.5% | **+104** (+58, +153) | 51% | 39% / 10% | 0.65 | 23% |
| reckless (loss 0.6, draw −0.4) | 46.0% | −28 (−73, +16) | 58% | 17% / 25% | 0.81 | 30% |

Strong contempt costs ~130 Elo and does not even reduce draws: undervaluing losses makes the search walk into lost
positions, and the extra risk is converted into losses, not wins. More sacrifices and early deficits, so the style knob
works, but at a price we won't pay. The mild aggressive utility stays the default; risk appetite has to come from the network.

## Data bug found and fixed (2026-11-28 22:50 UTC)
The first pass over the 42 older Elite months kept 0 games: before ~2023-12 the Elite PGNs carry no `TimeControl`,
`Termination` or `Opening` headers, and the filter required them. `filter_pgn.py` now takes the speed from the event name
for those months, skips the termination check, and detects gambits from a hand-written list of 27 well-known gambit move
orders (King's, Evans, Danish, Smith-Morra, Benko, Budapest, Blackmar-Diemer, …). 2023-11 now keeps 284,071 of 284,773
games, 3.1% flagged as gambits. Empty outputs were moved aside, and preparation restarted at 22:51.

## ft-gambit finished (2026-11-28 23:47 UTC)
| step | puzzle Elo | top-1 (Elite val) | value CE |
|---|---|---|---|
| 0 (= r2 final) | 1,975 | 58.8% | 0.844 |
| 10k | 1,895 | 57.7% | 0.853 |
| 30k | 1,935 | 57.9% | 0.850 |
| 60k (final) | 1,950 | 58.4% | 0.845 |

The gambit-rich data costs 25 puzzle Elo and 0.4 points of top-1 on Elite games after the cool-down (top-1 is partly a
style measure here: the net now predicts Elite moves less often because it prefers gambit-player moves). Strength and
style vs r2 are measured net vs net (no search and 160 sims, 200 games each) after the search-tuning matches.

## r3 started (2026-11-28 23:47 UTC)
r3 began right after ft-gambit. The loader filled its 372M-position GPU buffer from the 15 newest fresh months
(2022-08 → 2023-11), all unseen by r2; preparation of the remaining older months continues but won't be loaded by this run.
- Stopped preparing the remaining older months at 23:52 (2022-07 and older): r3 cannot load them, and the 10 shard workers were starving the CPU-bound search-tuning matches.

### Search tuning, round 1 (r2 final vs itself, 200 games each, 160 sims, aggressive utility)

Net vs net on the VM's GPU, so CPU contention cannot bias it. Each line changes one setting on side A; side B is the
old default (c_puct 1.5, fpu −0.2, no reuse).

| change on side A | score A | Elo A−B (±≈45) | draws |
|---|---|---|---|
| tree reuse between moves | 65.8% | **+113** | 42.5% |
| c_puct 1.0 (from 1.5) | 56.5% | **+45** | 46% |
| c_puct 2.5 (from 1.5) | 29.0% | −156 | 31% |
| fpu −0.5 (from −0.2) | running | | |

- **Tree reuse** is the biggest single gain found since the model grew to 39M parameters. Keeping the subtree under the
  move actually played means each search starts with tens to hundreds of visits already spent on the likely line, so
  160 sims behave like several hundred.
- **Lower c_puct** (trust the policy more, explore less) helps; much higher exploration is clearly worse. The policy is
  good enough that spreading visits away from its top moves wastes simulations.
- Round 2 is queued after the ft-gambit vs r2 match: reuse on both sides, c_puct 1.0 vs 1.5 and 0.75 vs 1.0, to check
  that the gains add up and to find the c_puct optimum with reuse on (`scripts/tune_search2.sh`).

**fpu −0.5 vs −0.2:** 52.5%, +17 Elo, within noise, and fewer sacrifices (0.55 vs 0.63 per game). Keep fpu −0.2.

### ft-gambit vs r2 final (200 games each, net vs net)

| | score ft-gambit | Elo | sacrifices/game ft vs r2 | early material deficit ft vs r2 |
|---|---|---|---|---|
| no search | 44.5% | −38 | 0.72 vs 0.52 | 31% vs 27% |
| 160 sims | 34.3% | −113 | 0.65 vs 0.45 | 29% vs 20% |

- The fine-tune does what it was meant to: about 40% more sacrifices and more games where it is down material early.
- The price is much bigger with search (−113) than without (−38). The value head is trained unweighted, but on a mix
  where gambit games dominate, so it has likely become over-optimistic about material-down positions. Search leans on
  the value head, so that error is amplified. The policy alone loses less.
- **Decision:** r2 (and r3) stay the main line. ft-gambit is published as a separate style-variant release for anyone
  who wants the more reckless bot. If a style fine-tune of r3 is done, it should keep the value head trained on the
  regular Elite mix (or frozen), so only the policy's move choice shifts.

### Search tuning, round 2 (tree reuse on both sides, 200 games each, 160 sims)

| side A | side B | score A | Elo A−B | draws | sacrifices/game A vs B |
|---|---|---|---|---|---|
| reuse, c_puct 1.0 | reuse, c_puct 1.5 | 55.5% | **+38** | 43% | 0.62 vs 0.72 |
| reuse, c_puct 0.75 | reuse, c_puct 1.0 | 51.8% | +12 (noise) | 64.5% | 0.51 vs 0.61 |

- The gains add up: c_puct 1.0 helps by about the same amount with reuse on as without (+38 vs +45), so the total over the
  old defaults is roughly **+150 Elo at equal simulations**.
- c_puct 0.75 gives no measurable gain, plays far more draws (64.5%) and sacrifices less. Too greedy a search narrows to
  the safest line, which works against the style goal.
- **Tuned search settings: tree reuse on, c_puct 1.0, fpu −0.2.** All later matches use them (`scripts/ladder_tuned.sh`
  passes them explicitly; `match.py` defaults stay at the old values so older results remain reproducible).

### Tuned search vs Stockfish (r2 final, started 04:35 UTC)

r2 final with tuned 400-sim search against Stockfish 16 at UCI_Elo 2900 (to compare with the untuned 64.5%) and 3190, the
highest limited-strength setting. Runs while r3 trains; the VM's CPU is otherwise idle.

### r3 progress

Puzzle Elo: 1975 at start (r2 final), 1925 at 20k, 1900 at 40k, 1870 at 60k, 1890 at 80k, 1940 at 100k. The dip is the
learning rate going back up from r2's cooled-down value to 2e-4; r2 gained +135 in its own cool-down, and r3's cosine
decay runs to 2e-5 by 240k. Expected to finish around 09:40 UTC.

### Tuned search vs Stockfish: results (r2 final, 400 sims, 100 games each)

| search | opponent | score | Elo (95% CI) | wins / draws / losses | sacrifices/game |
|---|---|---|---|---|---|
| old defaults | SF 2900 | 64.5% | +104 (+58, +153) | 39 / 51 / 10 | 0.65 |
| tuned | SF 2900 | 64.5% | +104 (+64, +147) | 34 / 61 / 5 | 0.49 |
| tuned | SF 3190 | 57.5% | **+53 (+12, +95)** | 26 / 63 / 11 | 0.63 |

- r2 with tuned search **beats Stockfish 16 at its strongest limited setting (UCI_Elo 3190)**.
- Against 2900 the score is unchanged, but losses halve (10 → 5) and draws rise (51% → 61%). The self-play gain
  (+150) does not show up as a higher score here. Two likely reasons: the UCI_Elo scale is compressed at the top at
  0.1 s/move (2900+104 ≈ 3000 and 3190+53 ≈ 3240 cannot both be right), and the tighter search converts fewer
  advantages into wins against a much stronger-on-tactics opponent, drawing instead.
- **Style tension:** the tuned search is more solid. It sacrifices less (0.49 vs 0.65 per game against 2900) and draws
  more. To counter that, a "bold" utility between aggressive and reckless was added (`Style(0.7, −0.25)`: draw worth
  −0.25, loss weighted 0.7). It is being tested against SF 3190, followed by a match against full-strength Stockfish 16
  as an upper reference (`scripts/style_top.sh`, started 06:25 UTC).

r3: puzzle Elo 1945 at 120k and **1980 at 140k**, already above r2 final (1975), with 100k steps of decay still to go.

**Bold utility vs SF 3190 (tuned 400 sims):** 54.0%, +28 (−15, +72), draws 60%, 0.68 sacrifices/game, against
aggressive's 57.5% / 63% draws / 0.63. Slightly more adventurous, slightly weaker, both within noise. Not adopted.

### Search round 3: repetition bug, adaptive simulations, policy temperature (queued 07:55 UTC)

**Bug found:** the search copied the game board without its move history (`copy(stack=False)`), so it never saw
repetitions involving positions played before the current move. It only noticed a threefold repetition that happened
entirely inside its own tree. It could therefore walk into a draw by repetition while its value head still rated the
position as good, or miss a repetition that would save a lost game. That costs strength and works against the
aggressive style.

New search options (`src/search.py`, off by default so earlier results stay reproducible):
- `rep`: any repetition of a position, from the game since the last pawn move or capture or earlier in the same line,
  is scored as a draw. This is the usual twofold rule. Checked locally: with it on, the repeating move scores exactly
  the draw utility (−0.15); without it, the value head rated the same position at −0.01.
- `adaptive`: the simulations per move are spread by how sharp the position is. Budget ∝ 1 − top prior + 0.15,
  clipped to 0.25–3× and renormalised so the batch mean stays the same. Obvious moves (a forced recapture) get fewer
  simulations, unclear positions get more, and the total compute is unchanged.
- `ptemp`: policy temperature on the priors (>1 flattens).

Round 3 (`scripts/tune_search3.sh`), all net vs net with the tuned base on both sides: repetition-aware, adaptive and
ptemp 1.4, each against tuned at 160 sims (200 games each, run in parallel), then 800 vs 400 simulations (100 games)
to measure the gain from more search.

**r2 tuned 400 sims vs full-strength Stockfish 16** (no strength limit, 1 thread, 16 MB hash, 0.1 s/move, 100 games):
25.5%, −186 (−244, −137), 5 wins / 41 draws / 54 losses. The 1.09 "sacrifices" per game here are mostly material
lost to Stockfish's tactics rather than chosen sacrifices. The rule only sees "2+ points down 3–6 plies later". An
upper reference point: r2 holds full Stockfish to a draw or better in 46% of games, with five wins.

**Policy temperature 1.4 vs 1.0 (round 3):** 54.0%, +28 (−3, +59), 59% draws, 0.58 vs 0.77 sacrifices/game. A
possible small gain, but the interval includes zero and it costs style. Not adopted.

## Overnight queue (29 Nov, ~09:10–21:15 UTC, local machine offline)

Everything runs on the VM from `scripts/overnight.sh` (logs: `joblogs/overnight-progress.log` on the VM); results are
synced and published when the local machine is back. Budget: about 100 units left above the 70% floor, enough for
about 12.2 A100 hours, so the VM can run the full window; no new long job starts after 19:45 UTC.

1. Wait for r3 (240k steps).
2. **ft-r3**: a policy-style fine-tune of r3, 30k steps, on the regular Elite mix rather than the gambit-heavy one, with
   stronger policy weights (sacrifices ×3.0, gambits ×2.5, draws 0.5, losses 0.35). The ft-gambit lesson: the value
   head is unweighted, but the data mix still decides what it learns. Keeping the normal mix should keep it calibrated
   while the policy shifts towards sharper moves.
3. Adopt the round-3 options whose 95% interval is above zero (`scripts/pick_search.py`).
4. r3 vs r2, without search and at 160 sims with the best search.
5. ft-r3 vs r3, without search and at 160 sims.
6. With the CPU quiet: r3 with the best search at 400 sims vs Stockfish 3190, full Stockfish 16, and 2900; ft-r3 vs
   SF 3190 if it lost no more than ~35 Elo to r3.
7. Time per move for one game at a time at 400 and 800 sims (`scripts/bench_search.py`), to compare with Stockfish's
   0.1 s per move.
8. r3 at 800 sims vs full Stockfish if 800 beat 400 by at least +30 on r2; then 200 games vs SF 3190 for a tighter
   interval, if it can start before 19:00 UTC.

**Round 3 results** (side A changed, both sides reuse + c_puct 1.0, 160 sims, 200 games):

| side A | score | Elo (95% CI) | draws | sacrifices/game A vs B |
|---|---|---|---|---|
| repetition-aware | 52.5% | +17 (−14, +50) | 56% | 0.71 vs 0.71 |
| adaptive simulations | 47.8% | −16 (−48, +17) | 55% | 0.69 vs 0.66 |
| policy temperature 1.4 | 54.0% | +28 (−3, +59) | 59% | 0.58 vs 0.77 |

- **Repetition-aware search is adopted.** It fixes a correctness bug, its estimate is positive and it costs no style.
  The overnight rule was changed before it ran: a bug fix is kept unless its estimate is negative.
- Adaptive simulations (by top prior) do not help. The top prior is probably a poor sharpness signal: positions where
  the policy is confident but wrong are exactly where search matters. Dropped.
- Policy temperature 1.4 is not adopted: the interval includes zero and it costs style.
- The r3 Stockfish ladder overnight therefore uses reuse + c_puct 1.0 + repetition-aware search, one small change
  from r2's tuned ladder (+17 ± 32 in self-play).

## Lost VM: r3 and the overnight results (29 Nov)

The A100 VM was shut down at about 10:45 UTC, almost exactly 24 hours after it was created. Colab ends a runtime after
at most 24 hours, and the overnight plan did not account for that. With the local machine offline from about 09:30
UTC, nothing after that was synced, so the VM took with it:
- **the finished r3 checkpoint** (its last synced eval: puzzle Elo **2,025** at 220k steps, +50 over r2; top-1 59.0%);
- the overnight queue: r3 vs r2, the policy-style fine-tune ft-r3, the r3 Stockfish ladder, the 800 vs 400 simulation
  test and the timing benchmark.

Billing stopped with the VM, so the overnight loss cost about 10 units, not 100. r2, ft-gambit, every search-tuning
result and r3's metrics up to 223.8k steps are safe.

**Lessons, now part of the setup:**
- Plan every VM job inside 24 hours from the VM's creation.
- Copy each checkpoint off the VM as soon as it is written (`scripts/pull_ckpts.sh`), not only metrics.
- Never let a finished model exist only on the VM.

**r3b (redo, shorter):** init r2 final, the same 16 fresh Elite months (2022-08 to 2023-11, rebuilt on the new VM),
120k steps instead of 240k, peak learning rate 1e-4 instead of 2e-4 to avoid r3's early dip (r3 lost 105 puzzle Elo
in its first 60k steps before recovering), cosine to 2e-5 (`scripts/start_r3b.sh`). About 5 hours on an A100. At
13:45–14:10 UTC Colab had no A100 (and no G4) to assign; H100 is not available on this account. A retry loop requests
one every 2 minutes (`scripts/get_a100.sh`).

**r3b started 15:32 UTC** on a new A100 (assigned on the 8th try, 15:27 UTC). The r2 weights were fetched on the VM
from the public `r2-final` release, because the upload API rejects a 156 MB file. Its SHA-256 matches the release.
The data rebuild and training run side by side, and each checkpoint is copied to the local machine as it is written.
Expected end: about 21:00 UTC. The VM's 24-hour limit is 15:27 UTC on 30 Nov.

**Second VM lost (idle reclaim), 29 Nov.** The second A100 was released about 20 minutes after it was created
(about 3 units used) before r3b wrote any checkpoint. The local machine went to sleep at 15:43 UTC. After that no
client talked to the VM, and Colab reclaimed it as idle. The first VM survived hours without the local machine only
because a `colab exec` kernel job (the queue runner) kept its kernel busy. Fix: `scripts/kernel_keepalive.py` now
runs in the kernel for the whole job (a heartbeat every 10 minutes for up to 23 hours), so the runtime counts as
busy whether or not the local machine is awake. Relaunching r3b with it (`scripts/get_a100.sh`).

**Budget raised to 85%** of the starting balance (406.89 → up to 345.9 units, watchdog floor 61.0), at the user's
request, so that r3b and its evaluation can finish. **Third A100** assigned at 21:07 UTC. r3b started 21:09 UTC with
the kernel keep-alive running (`colab status` shows BUSY). Expected end: about 02:30 UTC on 30 Nov. The VM's 24-hour
limit is 21:07 UTC on 30 Nov.

## 2026-11-30 01:25 UTC: r3b finished

r3b (r2-final continued for 120k steps at lr 1e-4 → 2e-5 on 16 months of Lichess games, 2022-08 to 2023-11, that r2 never
saw) finished in 4 h 16 min on the third A100. Every checkpoint was copied to the Mac as it was written.

| model | puzzle Elo | policy CE | top-1 | value CE |
|---|---|---|---|---|
| r2-final | 1,975 | 1.2003 | 58.76% | 0.8439 |
| r3b, 20k steps | 1,935 | 1.2271 | 58.12% | 0.8519 |
| r3b, 60k steps | 2,000 | 1.2147 | 58.37% | 0.8507 |
| r3b, final (120k) | 2,000 | 1.1932 | 58.95% | 0.8450 |

The first 20k steps lost ground (the new months are a different, lower-rated mix than the Elite set and warm restarts
cost a little), then the model recovered and ended slightly ahead of r2 on policy and puzzles, level on value. First
match: r3b vs r2 without search, 51.5% (+10, 95% CI −28 to +49, 38% draws) over 200 games. That is a small gain at best;
the Stockfish ladder with the tuned search, already running on the VM, will settle whether r3b replaces r2.

## 2026-11-30 07:49 UTC: r3b evaluation queue finished; r3b and ft-r3b released

The whole queue ran on the VM unattended (post_r3b.sh), and the local finisher then copied the results and stopped the
VM. Spend for r3b + its evaluation: about 88 units (balance 206.8 → 118.9). 58 units remain above the 85% floor.

**r3b vs r2** (200 games, net vs net): 51.5% without search (+10, CI −28 to +49), **58.3% with 160 sims (+58, CI +17
to +100)**. The new data helps more with search than the raw policy suggests, plausibly through the value head.

**r3b vs Stockfish 16** (100 games each, tuned search = tree reuse + c_puct 1.0 + repetition-aware):

| opponent | r3b 400 sims | r2 400 sims tuned |
|---|---|---|
| UCI_Elo 2900 | 71.5% (43% draws) | 64.5% |
| UCI_Elo 3190 | 60.0% (56% draws) | 57.5% |
| full strength | 27.0% (5 W / 44 D / 51 L) | 25.5% (5 W / 41 D) |
| full strength, 800 sims | 31.5% (12 W / 39 D / 49 L) | – |

Network alone: 75.0% vs 2100, 38.5% vs 2500. Fitted ratings: **3,178 ± 55** with 400-sim search (r2 tuned 3,137),
**2,364 ± 57** network alone (r2 2,302). Doubling to 800 sims adds about +38 Elo against full Stockfish.

Speed: 3.85 s/move at 400 sims and 8.04 s/move at 800 sims on an A100, one game at a time. Stockfish gets 0.1 s/move,
so these ratings are at a large time advantage for us; the ladder measures strength per decision, not per second.

**ft-r3b** (r3b + 30k steps with sacrifices ×3.0, gambits ×2.5, draws 0.5, losses 0.35): 55.8% vs r3b without search
(+40, CI +1 to +81), 48.8% with 160 sims (−9, CI −47 to +30), puzzle Elo 2,045, 59% vs Stockfish 3190 (r3b 60%).
Sacrifices per game vs r3b: 0.96 vs 0.79 with search, 0.80 vs 0.72 without. Unlike ft-gambit (−113 with search), this
fine-tune is free in strength. The shorter run, the lower learning rate and starting from a model already trained on
the same mix are the likely reasons. Against Stockfish the extra sacrifices did not show (0.60 vs 0.70 per game), so the
style difference is clearest against human-like opponents.

Released: [r3b](https://github.com/ahdrage/gambit-chess-bot/releases/tag/r3b) (strongest) and
[ft-r3b](https://github.com/ahdrage/gambit-chess-bot/releases/tag/ft-r3b) (same strength, more sacrificial).

## 2026-11-30: plan for the last ~58 units (r4)

Balance 118.9, floor 61.0 (85% of the starting 406.89). One more run on unseen data, since that is what gave r3b
its +58, and the matches move off the A100: last round's match queue cost ~52 units because CPU-bound Stockfish games
ran at the A100's 8.16 units/h. An L4 costs 2.33 units/h.

- **r4 (A100, ~31 units)**: init ft-r3b (as strong as r3b with search, more sacrificial), Elite 2022-07 back to
  2021-04 (16 months no model has seen), 100k steps, lr 1e-4 → 2e-5, ft-r3b's style weights (sacrifices ×3.0,
  gambits ×2.5, draws 0.5, losses 0.35). `scripts/start_r4.sh`, launched by `scripts/launch_r4.sh`.
- **Matches (L4, ~15 units, capped at 6.5 h of new starts)**: r4 vs r3b and vs ft-r3b with search, Stockfish 3190 /
  2900 / full at 400 sims, no-search points vs 2100 and 2500, then 800 sims vs full Stockfish. `scripts/eval_r4.sh`.
- **Handoff** (`scripts/handoff_r4.sh`, local): when r4's final checkpoint is on the Mac, stop the A100, start an L4,
  upload r4 in 40 MB chunks (the upload API rejects 156 MB files), fetch r3b and ft-r3b from their releases with
  SHA-256 checks, run the queue, copy results back, stop the L4. If the Mac is asleep when training ends, the A100
  releases itself after 45 minutes.

Expected total ~46 units. The budget watchdog stays at 61.0.

## 2026-11-30: literature check, other approaches worth trying

Read papers and write-ups only (no source code). What they suggest for this project, ranked by expected Elo per
compute unit, with what our model already does:

| idea | evidence | we have it? | cost | verdict |
|---|---|---|---|---|
| **Board history as input** (last 7 positions) | Chessformer/Maia-3 ablation: top-1 54.0% → 55.4% with 7 past positions, no gain from 31 | no: one position + castling, en passant, halfmove clock | shards rebuilt with history; model warm-started with zero-initialised extra input embeddings, then ~100k+ steps | biggest known gap; next budget |
| **Board-dependent attention bias** (GAB: a small network mixes a few bias templates per head from the current board) | Chessformer: static learned bias +40 Elo, GAB +83 Elo over absolute encoding (≈ +43 over static) in Leela distillation; Lc0's similar "smolgen" reported as worth ~50% more model size | static learned bias only | ~5–10% more FLOPs; warm start possible (zero-initialised so it begins equal to the current model) | second; next budget |
| **Checkpoint averaging (SWA)** | Chessformer: "incrementally boosted performance" (no numbers) | no | free: average r4's last checkpoints, one match to test | worth testing now |
| **Reanalyse / search distillation**: run our search on stored human positions and train the policy on the visit distribution | MuZero Unplugged: works fully offline; improved targets as the network improves | no | search on millions of positions: A100-hours | promising but too expensive for the remaining budget |
| **Gumbel root search** (sequential halving) | Danihelka et al. 2022: big gains with very few simulations (≤16), parity at many | no | code only | small at 400 sims; skip for play |
| **Auxiliary targets** (future moves, KataGo-style) | KataGo: auxiliary policy targets from future moves help training; no chess numbers | no | small head + retrain | maybe, with the next retrain |
| **Rating weighting instead of filtering** | "Tracking vs Deciding" (2026): weighting by rating beats dropping low-rated games for sequence models | yes (rating-weighted loss, Elite data) | – | done |
| **Bigger model** | Chessformer/Maia-3 and DeepMind's searchless paper: steady gains with size | 39M | many A100-hours | not with this budget |
| **Engine-labelled data** (Stockfish action values) | DeepMind 2024: 270M model, Lichess blitz 2895 without search | – | – | excluded: breaks our human-games-only rule |
| **Self-play RL** | AlphaZero/Lc0 | – | far above budget | excluded |

Takeaway: the two largest known gains are architectural (history input, board-dependent attention bias) and need a
retrain of roughly one r3b-sized run each, which does not fit the ~12 units left after r4. Checkpoint averaging fits.
Endgame tablebases (exact solved results for ≤5 pieces) would help search in endgames but are a rules question, since
they are not human data.

Sources: Chessformer (arXiv 2605.19091), Monroe & Chalmers, Mastering Chess with a Transformer Model (arXiv 2409.12272),
Lc0 blog "Transformer Progress" (Feb 2024), Ruoss et al., Grandmaster-Level Chess Without Search (arXiv 2402.04494),
Li & Jiang, Tracking vs. Deciding (arXiv 2603.29761), Schrittwieser et al., MuZero Unplugged (arXiv 2104.06294),
Danihelka et al., Policy Improvement by Planning with Gumbel (ICLR 2022), Wu, Accelerating Self-Play Learning in Go
(arXiv 1902.10565), Zhang et al., ALLIE (ICLR 2025).

**Checkpoint averaging added to the r4 queue.** `scripts/avg_ckpts.py` takes the element-wise mean of checkpoints.
A free local check on r3b (mean of 40k, 80k and 120k steps): puzzle Elo 2,005, the same as r3b final (2,005 on the
Mac's MPS). So averaging does not hurt; whether it helps needs a match. For r4, the mean of 60k, 80k and 100k is built
on the Mac (`scripts/ship_swa_r4.sh`), uploaded to the L4 in chunks with a SHA-256 check, and played against r4 at
160 sims (200 games) before the 800-sim Stockfish match. Extra cost about 3–4 units.

**Correction (2026-11-30, 11:40 UTC):** `train.py` keeps a named checkpoint only every second `--ckpt-every` (every
40k steps here), so r4 has no 60k checkpoint. The averaging test now uses the mean of r4 at 80k and the final 100k.

## r4 results (2026-11-30)

r4 = ft-r3b continued for 100k steps on 16 months of 2021-04 to 2022-07 Lichess games (lr 1e-4 to 2e-5).
Final eval: val loss 1.211 (ft-r3b 1.193), top-1 58.6% (59.1%), puzzle Elo 2030 (2045; r3b 2000).

| match (L4) | games | r4 score | Elo diff (95% interval) |
|---|---|---|---|
| r4 vs r3b, 160 sims, tuned search | 200 | 47.5% | −17 (−59, +24) |
| r4 vs r3b, network only | 200 | 41.2% | −61 (−100, −25) |
| r4 vs ft-r3b, 160 sims | 200 | 41.5% | −60 (−102, −19) |
| r4 vs Stockfish 3190, 400 sims | 100 | 54.0% | +28 (−20, +77) |

**Verdict: r4 is not an improvement and is not released.** The network alone is clearly weaker than r3b, and with
search it is level with r3b at best and below ft-r3b. In the single Stockfish match it scored 54% against the level where r3b
scored 60% (100 games each, so not significant on its own, but pointing the same way). Likely cause: the restart at lr 1e-4
pulled the model away from ft-r3b and older (2021–22) games did not make up for it; the elite val set is also from
2025, but the head-to-head results do not depend on that.

**Lost results.** The Claude Code session on the Mac restarted twice during the evaluation. Background jobs started
from it (the kernel keep-alive, the result watcher and the budget watchdog) died with it, Colab reclaimed the idle L4
around 18:10 UTC, and the Stockfish 2900 / full-strength matches it had finished were never copied off. Lesson:
start keep-alives and watchers detached (`nohup`), and have the VM push its own results. The checkpoint-averaging test
(mean of r4 at 80k and 100k vs r4) was started on the Mac's GPU instead but stopped before it finished: with only two
late checkpoints, r4 not released and no further training run in the budget, its result could not change anything.
