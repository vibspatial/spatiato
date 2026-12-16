Yes—we can move to implementation. The core contracts in both roadmaps are now consistent enough to begin V0, followed by V1.

The roadmaps agree on:

- the fresh `core/multi_scale_cache_points/` package;
- explicit physical Parquet resolution without inspecting Dask graphs;
- `x`, `y`, and generic categorical `value`, defaulting to the physical `gene` column;
- validation returning `ValidatedPointsSource` directly;
- deterministic dataset-relative fragment ordering;
- Harpy-generated `uint64 point_id`;
- footer-first validation followed by one bounded content scan;
- no validation report, progress protocol, cancellation, or caller-supplied identity;
- benchmark measurements remaining outside the validation result.

The initial V0 scope is particularly clear and ready to implement: [`PointColumnSelection`, `ParquetPointsSource`, minimal errors, narrow exports, and tests](/Users/arne.defauw/VIB/napari_harpy/Roadmap/transcripts_visualization/validation_cache_29_7_26.md:387). The existing implementation also confirms that the planned V1 operations—checking backed state, using `locate_element`, and verifying a Dask dataframe—are viable with the current SpatialData API ([existing resolver](/Users/arne.defauw/VIB/napari_harpy/src/spatiato/_transcript_tiles.py:188)).

Before V2–V5 are frozen, I found four small issues worth resolving.



4. Gate C is sequenced incorrectly

Gate C is marked “after V5” but requires measured Xenium performance ([line 1011](/Users/arne.defauw/VIB/napari_harpy/Roadmap/transcripts_visualization/validation_cache_29_7_26.md:1011)); performance is measured in V6, and Phase 0’s definition of done also requires V6 ([line 1036](/Users/arne.defauw/VIB/napari_harpy/Roadmap/transcripts_visualization/validation_cache_29_7_26.md:1036)).

I recommend:

- Gate C after V5: approve the validation and error contracts;
- Gate D after V6: approve measured performance and readiness for the exact writer.

One later, non-blocking cleanup: the parent roadmap still asks to benchmark both 256- and 512-unit exact tiles ([line 1455](/Users/arne.defauw/VIB/napari_harpy/Roadmap/transcripts_visualization/multi_tile_cache_29_7_26.md:1455)), despite locking the initial schedule to a 512-unit exact level ([line 1470](/Users/arne.defauw/VIB/napari_harpy/Roadmap/transcripts_visualization/multi_tile_cache_29_7_26.md:1470)). I would benchmark 512 by default and use 256 only as a contingency if 512 exposes a concrete writer/layout problem.

One scope boundary is already consistent but worth emphasizing: `value` is semantically generic, but V1 supports only string-valued categorical columns ([line 82](/Users/arne.defauw/VIB/napari_harpy/Roadmap/transcripts_visualization/validation_cache_29_7_26.md:82)). It does not initially mean arbitrary numeric or binary values.

My conclusion: start V0 now. None of the remaining issues affects its models or tests. I would resolve the evidence and row-group-model points before implementing V2, and settle the mutation check and review-gate wording before V5. No files were changed during this review.
