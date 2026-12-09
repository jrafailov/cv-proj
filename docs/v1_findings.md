# V1 findings: contact sheet on a real original

Dec 7, 2026 · Maryam. The visual half of V1 was blocked on Will's rebuilt crops/originals
(F1, second step), which hadn't landed. Didn't need to wait: both test sets are built from
public Hugging Face datasets (`OwensLab/CommunityForensics-Eval`, `ComplexDataLab/OpenFake`),
and `datasets` is already a project dependency, so I streamed one real original directly.

**Source:** `OwensLab/CommunityForensics-Eval`, split `CompEval`, first row —
`000000017467.jpg`, 480x640, a COCO-sourced real photo. Not synthetic, not a stand-in.

**Result:** `docs/figures/v1_contact_sheet_real.png`, built with
`uv run python -m aigi.contact_sheet`.

At this size (480x640, about 2.5x the 256 target), the platform-vs-input difference is real
but subtle to the eye — this original isn't large enough to show R1's effect dramatically.
R1's own example uses a 4000px photo. RAISE (one of Eval's five real sources) holds the
largest originals; a RAISE example would show the effect far more clearly. The stream reads
rows in shard order (the roadmap warns about this directly), so the first several hundred rows
are all COCO-sized; finding a RAISE row means skipping much further into the stream, which is
slow over a plain streaming connection. Worth revisiting with either a larger skip, a shuffle
buffer, or once Will's real crops land and the dataset's size distribution is known directly
from the manifest's `width`/`height` columns instead of guessed at by streaming further in.

**Bottom line:** the visual tool and a first real example both exist now. A second, more
dramatic example (ideally RAISE, large) would make the slide version of this stronger, but
isn't a blocker — this already satisfies V1's "see what each order does" check.
