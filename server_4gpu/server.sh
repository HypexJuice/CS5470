CUDA_VISIBLE_DEVICES=0,1,2,3 \
NCCL_DEBUG=INFO \
NCCL_P2P_LEVEL=NVL \
NCCL_MIN_NCHANNELS=4 \
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3.1-8B \
    --tensor-parallel-size 4 \
    --swap-space 16 \
    --gpu-memory-utilization 0.98 \
    --max-num-batched-tokens 65536 \
    --max-num-seqs 512 \
    --max-model-len 8192 \
    --disable-log-requests \
    --enforce-eager \
    --enable-chunked-prefill \
    --disable-sliding-window
