"""Load and validate YAML experiment configurations.

Every config describes one tokenizer experiment: the ByteLevel pre-tokenizer,
the BPE trainer settings, the deterministic language-weighted sampling schedule
and optional verification fingerprints recorded from the submitted run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"

LANGUAGES = ("en", "fr", "ha", "sw", "yo", "am")
SCORED_LANGUAGES = ("ha", "sw", "yo", "am")
CONTEXT_LANGUAGES = ("en", "fr")
REQUIRED_TOKENIZERS_VERSION = "0.22.1"
TRAIN_ROWS_PER_LANGUAGE = 40_000
VALIDATION_ROWS_PER_LANGUAGE = 4_000


@dataclass(frozen=True)
class PreTokenizerConfig:
    type: str
    add_prefix_space: bool
    use_regex: bool

    @property
    def label(self) -> str:
        return "word_boundary" if self.use_regex else "raw_pieces"


@dataclass(frozen=True)
class TrainerConfig:
    vocab_size: int
    min_frequency: int
    initial_alphabet: str = "bytelevel"


@dataclass(frozen=True)
class WeightsConfig:
    units: dict[str, int]
    denominator: int

    def weighted_rows(self, per_language: int = TRAIN_ROWS_PER_LANGUAGE) -> int:
        return sum(per_language * self.units[lang] // self.denominator for lang in LANGUAGES)

    def multiplier(self, language: str) -> float:
        return self.units[language] / self.denominator


@dataclass(frozen=True)
class DatasetConfig:
    id: str
    revision: str


@dataclass(frozen=True)
class VerificationConfig:
    train_jsonl_sha256: str | None = None
    tokenizer_sha256: str | None = None
    validation_score: float | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    role: str
    description: str
    pre_tokenizer: PreTokenizerConfig
    trainer: TrainerConfig
    weights: WeightsConfig
    dataset: DatasetConfig
    verification: VerificationConfig = field(default_factory=VerificationConfig)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ValueError(f"{context}: missing required key {key!r}")
    return mapping[key]


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return value


def parse_config(raw: dict[str, Any], *, source: str = "<memory>") -> ExperimentConfig:
    """Validate a parsed YAML mapping and return a typed configuration."""
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: top-level YAML value must be a mapping")

    name = str(_require(raw, "name", source))
    if not name or any(char.isspace() for char in name):
        raise ValueError(f"{source}: name must be a non-empty token without spaces")
    role = str(_require(raw, "role", source))
    if role not in {"submitted", "ablation"}:
        raise ValueError(f"{source}: role must be 'submitted' or 'ablation'")
    description = str(_require(raw, "description", source))

    pretok_raw = _require(raw, "pre_tokenizer", source)
    if not isinstance(pretok_raw, dict):
        raise ValueError(f"{source}: pre_tokenizer must be a mapping")
    pretok_type = str(_require(pretok_raw, "type", source))
    if pretok_type != "bytelevel":
        raise ValueError(f"{source}: only the 'bytelevel' pre-tokenizer is supported")
    pre_tokenizer = PreTokenizerConfig(
        type=pretok_type,
        add_prefix_space=_validate_bool(
            _require(pretok_raw, "add_prefix_space", source),
            f"{source}: pre_tokenizer.add_prefix_space",
        ),
        use_regex=_validate_bool(
            _require(pretok_raw, "use_regex", source),
            f"{source}: pre_tokenizer.use_regex",
        ),
    )

    trainer_raw = _require(raw, "trainer", source)
    if not isinstance(trainer_raw, dict):
        raise ValueError(f"{source}: trainer must be a mapping")
    vocab_size = int(_require(trainer_raw, "vocab_size", source))
    if not 256 <= vocab_size <= 10_000:
        raise ValueError(f"{source}: vocab_size must be in [256, 10000], got {vocab_size}")
    min_frequency = int(_require(trainer_raw, "min_frequency", source))
    if min_frequency < 0:
        raise ValueError(f"{source}: min_frequency must be non-negative")
    alphabet = str(trainer_raw.get("initial_alphabet", "bytelevel"))
    if alphabet != "bytelevel":
        raise ValueError(f"{source}: initial_alphabet must be 'bytelevel'")
    trainer = TrainerConfig(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        initial_alphabet=alphabet,
    )

    weights_raw = _require(raw, "weights", source)
    if not isinstance(weights_raw, dict):
        raise ValueError(f"{source}: weights must be a mapping")
    units_raw = _require(weights_raw, "units", source)
    if not isinstance(units_raw, dict) or set(units_raw) != set(LANGUAGES):
        raise ValueError(
            f"{source}: weights.units must define exactly {', '.join(LANGUAGES)}"
        )
    units = {}
    for language in LANGUAGES:
        value = units_raw[language]
        if type(value) is not int:
            raise ValueError(f"{source}: weight for {language!r} must be an integer")
        units[language] = value
    denominator = int(_require(weights_raw, "denominator", source))
    if denominator < 1:
        raise ValueError(f"{source}: weights.denominator must be positive")
    if any(value < denominator for value in units.values()):
        raise ValueError(
            f"{source}: every weight unit must be >= denominator so no train row is dropped"
        )
    weights = WeightsConfig(units=units, denominator=denominator)

    dataset_raw = _require(raw, "dataset", source)
    if not isinstance(dataset_raw, dict):
        raise ValueError(f"{source}: dataset must be a mapping")
    dataset = DatasetConfig(
        id=str(_require(dataset_raw, "id", source)),
        revision=str(_require(dataset_raw, "revision", source)),
    )

    verification_raw = raw.get("verification") or {}
    if not isinstance(verification_raw, dict):
        raise ValueError(f"{source}: verification must be a mapping when present")
    verification = VerificationConfig(
        train_jsonl_sha256=verification_raw.get("train_jsonl_sha256"),
        tokenizer_sha256=verification_raw.get("tokenizer_sha256"),
        validation_score=(
            None
            if verification_raw.get("validation_score") is None
            else float(verification_raw["validation_score"])
        ),
    )

    return ExperimentConfig(
        name=name,
        role=role,
        description=description,
        pre_tokenizer=pre_tokenizer,
        trainer=trainer,
        weights=weights,
        dataset=dataset,
        verification=verification,
    )


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate one YAML experiment configuration."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return parse_config(raw, source=str(path))


def config_paths(config_dir: str | Path = CONFIG_DIR) -> list[Path]:
    """Return all experiment configs sorted by filename."""
    return sorted(Path(config_dir).glob("*.yaml"))


def load_all_configs(config_dir: str | Path = CONFIG_DIR) -> dict[str, ExperimentConfig]:
    configs = {}
    for path in config_paths(config_dir):
        config = load_config(path)
        if config.name in configs:
            raise ValueError(f"duplicate experiment name {config.name!r}")
        configs[config.name] = config
    return configs


def submitted_config(config_dir: str | Path = CONFIG_DIR) -> ExperimentConfig:
    matches = [cfg for cfg in load_all_configs(config_dir).values() if cfg.role == "submitted"]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one submitted config, found {len(matches)}")
    return matches[0]


def ablation_config_paths(config_dir: str | Path = CONFIG_DIR) -> list[Path]:
    selected = []
    for path in config_paths(config_dir):
        if load_config(path).role == "ablation":
            selected.append(path)
    return selected
