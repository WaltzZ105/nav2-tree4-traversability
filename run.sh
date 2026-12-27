#!/usr/bin/env bash
set -euo pipefail
umask 077
export NAV2_JOB_NAME=robotwin
cd "$(dirname "$0")"
export NAV2_DATA="${NAV2_DATA:-$PWD/data}" NAV2_WORK="${NAV2_WORK:-$PWD/work}" NAV2_MODEL="${NAV2_MODEL:-$PWD/model}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_MAX_CONNECTIONS=1 MAX_PIXELS=1003520 IMAGE_MIN_TOKEN_NUM=4 MIN_PIXELS=4096
export NVTE_TORCH_COMPILE=0 PYTORCH_ALLOC_CONF=expandable_segments:True NAV2_VERIFY_UPDATE=1
unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN PYTORCH_CUDA_ALLOC_CONF
if [[ -d "$PWD/third_party/SimpleVLN" ]]; then
    export SIMPLEVLN_ROOT="${SIMPLEVLN_ROOT:-$PWD/third_party/SimpleVLN}"
fi
export PYTHONPATH="$PWD:$PWD/third_party/ms-swift:${PYTHONPATH:-}"
export NAV2_SMOKE="${NAV2_SMOKE:-0}" NAV2_EVAL="${NAV2_EVAL:-0}"
case "$NAV2_SMOKE:$NAV2_EVAL" in 0:0|0:1|1:0|1:1) ;; *) exit 2;; esac
if [[ -n "${NAV2_TEST_MICRO:-}" ]]; then
    echo 'Training and smoke use the same fixed batch. Unset NAV2_TEST_MICRO.' >&2
    exit 2
fi
micro=8
if [[ "$NAV2_SMOKE" == 1 ]]; then
    mode=smoke
    save=1
    name="run-m$micro"
else
    mode=full
    name=run
    save=400
    if [[ -n "${NAV2_SMOKE_STEPS:-}" ]]; then
        echo 'Unset smoke-only variables before full training.' >&2
        exit 2
    fi
fi
root="$NAV2_WORK/$mode"
export NAV2_RUN="${NAV2_RUN_ROOT:-$NAV2_WORK/traversability}/$mode/$name"
mkdir -p "$root"
command="${1:-help}"
shift || true
case "$command" in
    labels) exec python fetch_labels.py ;;
    test) test -f tests/test_traversal.py && exec python -m unittest discover -s "$PWD/tests" -v || exit 1 ;;
    index) exec python -u index_data.py ;;
    check) exec python -u check_inputs.py ;;
    cache)
        exec 9>"$root/cache.lock"
        flock -n 9
        python -u -m torch.distributed.run --standalone --nproc_per_node=4 cache_features.py
        exec python cache_features.py --verify ;;
    verify) exec python cache_features.py --verify --deep ;;
    evaluate) exec python evaluate.py "$@" ;;
    train|resume)
        exec 8>"$root/train.lock"
        flock -n 8
        export NAV2_RESUME=0
        if [[ "$command" == resume ]]; then export NAV2_RESUME=1; fi ;;
    *) echo 'Use bash run.sh labels|test|index|check|cache|verify|train|resume|evaluate' >&2; exit 2 ;;
esac
[[ $# == 0 ]] || { echo 'Unexpected training arguments' >&2; exit 2; }
NAV2_BASE_HASH=$(python preflight.py)
export NAV2_BASE_HASH
echo "Tree4 $mode $command, $micro x 4 x $((80 / micro)) = 320, 9039 schedule, online eval=$NAV2_EVAL"
exec python -Bu -m torch.distributed.run --standalone --nproc_per_node=4 train.py \
    --model "$NAV2_MODEL" --model_type qwen3_5 --template qwen3_5 --enable_thinking false \
    --dataset "$root/dataset.jsonl" --dataset_shuffle false --train_dataloader_shuffle false --strict true \
    --tensor_model_parallel_size 1 --sequence_parallel false --padding_free true --packing false \
    --micro_batch_size "$micro" --global_batch_size 320 --train_iters 9039 \
    --freeze_llm false --freeze_vit true --freeze_aligner true \
    --recompute_granularity full --recompute_method block --recompute_num_layers 12 \
    --finetune true --mtp_num_layers 0 --attention_backend auto \
    --cross_entropy_loss_fusion false --calculate_per_token_loss false \
    --lr 6e-5 --lr_warmup_iters 30 --lr_decay_style cosine --min_lr 0 \
    --adam_beta1 0.9 --adam_beta2 0.999 --weight_decay 0.01 --clip_grad 1 \
    --use_distributed_optimizer false --overlap_param_gather false \
    --save_safetensors true --no_save_optim true --no_save_rng true \
    --save_steps "$save" --max_length 40960 --dataloader_num_workers 2 --dataset_num_proc 1 \
    --logging_steps 1 --eval_iters 0 --output_dir "$NAV2_RUN/swift"
