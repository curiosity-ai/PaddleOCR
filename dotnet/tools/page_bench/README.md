# Page benchmark

Twelve synthetic A4 pages at 100 dpi (827x1170), rendered with a browser and then made to look
scanned: skew, uneven light, blur, noise, JPEG. Between them they cover the ways the pipeline
handles a page: plain letters and book text, two columns, ruled and unruled tables, displayed and
inline formulas, lists, a poor scan, and pages that mix all of it. `pages/truth.json` holds what is
printed on each one.

```bash
# from dotnet/, after `dotnet build -c Release`
paddleocr-sharp bench --pages tools/page_bench/pages --rounds 3 --results run.json --output-dir out
paddleocr-sharp bench --pages tools/page_bench/pages --rounds 3 --compare run.json     # later, or elsewhere
python3 tools/page_bench/score.py tools/page_bench/pages/truth.json out                 # accuracy
```

Every run first measures the machine, warm: core count, instruction sets, FMA rate per thread and
over all threads, read bandwidth of each cache level and of memory. `--results` stores those figures
with the timings and `--compare` prints them above the new ones: **if the two machine blocks differ,
the speed-up column compares machines as well as builds.** All pages are then parsed once untimed, so
nothing timed is waiting for the JIT, the page cache or a pool. `--only 01,07` restricts a run to a
few pages, `PADDLEOCR_SHARP_AMX=off` measures the path a CPU without AMX takes.

`render_pages.js` (needs `katex` and `playwright`) and `degrade.py` regenerate the pages; pass
another dpi to `degrade.py` for the same set at another resolution.

`results/` holds the runs behind the "Twice as fast at 100 dpi" section of `CLAUDE.md`, before and after,
for `--compare`.
