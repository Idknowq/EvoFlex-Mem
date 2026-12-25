# FlexA-Mem attribution

[Wujiang Xu, FlexA-Mem at 37ba0ce2b4d14f6746e819b6a2d728ad74c364f2](https://github.com/WujiangXu/Flex-Amem/tree/37ba0ce2b4d14f6746e819b6a2d728ad74c364f2) provides the unmodified Python files in [src/flexamem](../../src/flexamem). See the original [MIT license](LICENSE), [notice](NOTICE) and [third-party licenses](licenses/). The notice describes the entire upstream distribution. This repository includes the subset used by EvoFlex and its LoCoMo experiments.

The LoCoMo runner imports the shared LongMemEval factory. All memory and method modules are retained because their contents determine the upstream build identifier. The AppWorld and SWE-bench runners, upstream experiment outputs, model weights and datasets are omitted.

[SHA256SUMS](SHA256SUMS) lists paths relative to the repository root. The benchmark scripts verify the source against this manifest without needing Git history. To update the snapshot, review upstream changes and licenses, copy files from the chosen revision, update the revision in scripts/project.py and regenerate the hashes. Revalidate build IDs and cached prompt parity before reusing any saved results.
