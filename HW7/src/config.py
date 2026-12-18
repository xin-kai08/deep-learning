"""Model, sequence-length, and training defaults."""

# ============================================================================
# Model & Data
# ============================================================================
# Required pretrained encoder and tokenizer; do not change MODEL_NAME.
MODEL_NAME = "answerdotai/ModernBERT-base"
DOMAINS = ("multi_news", "pubmed", "summscreen")

# Fixed competition weights; keep these values unchanged.
DOMAIN_WEIGHTS = {"multi_news": 0.4, "pubmed": 0.4, "summscreen": 0.2}

# Limits include the special tokens added by the tokenizer.
MAX_SOURCE_LENGTH = 5120
MAX_TARGET_LENGTH = 512

DECODER_LAYERS = 6
DECODER_FFN_DIM = 3072
NUM_HEADS = 12
DROPOUT = 0.2

# Experiment 4: fine-tune the encoder; keep its built-in dropout unchanged.
FREEZE_ENCODER = False


# ============================================================================
# Training & Generation
# ============================================================================
SEED = 2026
EPOCHS = 20
EARLY_STOPPING_PATIENCE = 3
BATCH_SIZE = 4
ACCUMULATION_STEPS = 8  # Single-GPU effective batch: 4 * 8 = 32.

LEARNING_RATE = 2e-4  # Decoder / output projection.
ENCODER_LEARNING_RATE = 5e-6  # Smaller encoder updates than experiment 2.
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

LOSS_CHUNK_SIZE = 64
GRADIENT_CHECKPOINTING = True

# Deterministic greedy decoding for validation and final prediction.
SAMPLING = False
TOP_K = 50
TOP_P = 0.9
