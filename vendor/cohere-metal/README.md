# cohere-metal

[BradleyFarquharson/cohere-metal](https://github.com/BradleyFarquharson/cohere-metal)
at `6a63cfa0d53b4153ec0430e861e3fc058f007e48` (MIT, `LICENSE`): its
`Sources/CohereMetal`, unchanged. `build.rs` compiles it into the Mac app, and
the iPhone app uses `Package.swift` here.

`nano-q8q4/` holds the small files of the 8-bit Cohere Transcribe 2.0 Nano
export. They describe `cohere-transcribe-2.0-nano-metal-q8q4.bin`, which both
apps download from this repository's `cohere-metal-nano-q8q4-1` release, so
replace them together:

```sh
tools/export.py --encoder-quant q8 --decoder-quant q4 --out nano-q8q4
```
