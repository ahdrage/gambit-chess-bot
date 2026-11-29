# Gambit chess bot

A chess engine trained from scratch on public human games, built to play **aggressive, gambit-leaning, risk-taking**
chess — while getting as strong as a ~285 compute-unit Google Colab budget allows.

Everything here is logged as it happens:

- **[RESEARCH_LOG.md](RESEARCH_LOG.md)**: approach, design decisions, experiments, results and their interpretation.
- **[PROGRESS.md](PROGRESS.md)**: auto-generated snapshot of every training run's evals, every match and the compute spend,
  refreshed from the training VM every 30 minutes while runs are active (`scripts/progress_loop.sh`).
- `runs/<run>/metrics.jsonl`: the raw training and eval log of each run; `runs/<group>/matches/*.json`: every match result.

## Current standing

| model | puzzle Elo (no search) | vs Stockfish 16 (limited strength, 0.1 s/move) |
|---|---|---|
| r1-small (6.5M params, 82M positions) | 1,725 | ≈2,050 without search, ≈2,600 with 96-simulation search |
| r2 final (39M params, 236M positions) | 1,975 | 68% vs SF 2100 without search; **64.5% (+104) vs SF 2900 with 400-simulation search** |

Ongoing: search tuning (tree reuse +113 Elo, c_puct 1.0 +45 so far) and r3 (r2 continued on 42 months of games it has never seen).
See [PROGRESS.md](PROGRESS.md) for the live numbers.

## Weights

Model weights are published as GitHub releases (too big for git):

| release | model | puzzle Elo | strength |
|---|---|---|---|
| [r2-final](https://github.com/ahdrage/gambit-chess-bot/releases/tag/r2-final) | 39M, 236M positions | 1,975 | 64.5% (+104) vs Stockfish 2900 with 400-sim search |
| [ft-gambit](https://github.com/ahdrage/gambit-chess-bot/releases/tag/ft-gambit) | r2 + 60k-step gambit fine-tune (style variant) | 1,950 | 113 Elo below r2 with search; 40% more sacrifices per game |

```bash
gh release download r2-final --repo ahdrage/gambit-chess-bot   # gambit-r2-final.pt, 156 MB
cd src && python match.py --a ../gambit-r2-final.pt --b stockfish:2500 --val <val shard> --sims 400 --out result.json
```

r3 will be added as a release when it finishes.

## Ground rules

- **Clean-room.** No source code of any open-source chess engine was read. The design comes from general ML and chess
  knowledge. `python-chess` is used only as a rules library (move generation, PGN parsing).
- **Human games only as training data**: the [Lichess Elite Database](https://database.nikonoel.fr/) and the
  [Lichess monthly dumps](https://database.lichess.org/). No engine evaluations are used as labels.
- Other engines appear only as opponent binaries in matches (Stockfish 16 via UCI `UCI_LimitStrength`).

## How it works

- **Input**: 64 square tokens from the side-to-move's view (board mirrored for black), plus castling rights,
  en-passant file and halfmove clock.
- **Network** (`src/model.py`): pre-LN transformer over the squares with a learned square-pair attention bias.
  Policy = bilinear from-square × to-square attention (4096 logits) + 72 underpromotion logits; value = win/draw/loss.
- **Style in training** (`src/train.py`): the policy loss is weighted by game outcome (wins count more than draws and
  losses), by the mover's rating, extra for gambit openings and for material sacrifices in games the sacrificer did not
  lose. The value head stays unweighted so it remains calibrated.
- **Search** (`src/search.py`): batched PUCT tree search over many games at once with a risk-seeking utility
  `P(win) − loss_weight·P(loss) + draw_value·P(draw)`; optional tree reuse between moves.
- **Evaluation**: puzzle Elo on 3,878 Lichess puzzles (`src/puzzles.py`), and matches (`src/match.py`) against
  Stockfish at fixed `UCI_Elo` levels and between our own versions, with style statistics (sacrifices per game, early
  material deficits, draw rate).

## Layout

```
src/        encoding, model, training, search, matches, puzzle eval
scripts/    data pipeline (filter_pgn.py, build_shards.py, vm_prepare.sh), VM job helpers, match ladders,
            progress publishing (build_progress_md.py, publish_progress.sh), budget watchdog
runs/       per-run metrics.jsonl + config.json, and match results
dashboard/  data files behind the live dashboard
logs/       compute balance log and data-pipeline logs
data/       puzzles_eval.json (Lichess puzzles, CC0); game shards are rebuilt by the scripts, not stored
```

## Reproducing

```bash
pip install -r requirements.txt
# on the Colab VM (the scripts expect the repo at /content): download + filter + shard Elite months into data/shards/
bash scripts/vm_prepare.sh 2025-11 2025-10 2025-09
python src/train.py --data data/shards --puzzles data/puzzles_eval.json --run runs/my-run \
  --d 512 --layers 12 --heads 8 --attn-bias 1 --batch 1024 --lr 4e-4 --steps 230000
python src/match.py --a runs/my-run/ckpt_final.pt --b stockfish:2500 --val <val shard> --sims 400 --out result.json
```

Training ran on a single Colab A100 (about 8k positions per second for the 39M model). Checkpoints are not stored in git
because of their size.

## License

Code and released model weights: [MIT](LICENSE). Lichess game and puzzle data are released under CC0.
