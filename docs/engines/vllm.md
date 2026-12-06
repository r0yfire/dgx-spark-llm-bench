# vLLM, Spark build (`vllm`)

The AEON vLLM image built for the Spark, run in Docker, pinned by digest ([What is pinned](../../README.md#what-is-pinned)). It gets the API key as `VLLM_API_KEY` in its container's environment, and the key-checking middleware every vLLM server here gets ([Security](../security.md#the-api-key)).

vLLM drafts with the model's MTP head, 4 tokens by default (`VLLM_SPEC`). The AEON image also contains vLLM's DFlash support, but its DFlash2 drafter failed to start there (`FlashInferImpl.__init__() got an unexpected keyword argument 'use_mm_prefix'`), so it is not the default.

RedHatAI's stock NVFP4 checkpoint (`qwen27b`) records GPTQ activation ordering (`"actorder": "static"`) on its FP8 per-channel group, and the compressed-tensors version in the image refuses that at startup ("Must use group or tensor_group quantization strategy in order to apply activation ordering"). Static ordering only changes how the weights were calibrated, not how they are stored, and vLLM's FP8 and NVFP4 kernels do not read it. So spark-llm writes a copy of `config.json` with only those flags cleared (`$SPARK_LLM_HOME/vllm-config/`) and mounts it over the original in the container. The downloaded files stay as the Hub has them, and models that need no correction get none. `spark-llm speed` records the correction as `config_fix`.

## Settings and logs

Settings: `VLLM_IMAGE`, `VLLM_GPU_UTIL`, `VLLM_SPEC`, `VLLM_EXTRA` (`QWEN_EXTRA` still works) and `DRAFTER_27B_REPO` ([Settings](../../README.md#settings)).

The server's log: `docker logs llm-<model>`.
