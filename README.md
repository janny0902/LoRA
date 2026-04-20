# LoRA Study Superproject

이 저장소는 LoRA 학습/실험을 위한 상위(superproject) 저장소입니다.

핵심 구조는 다음과 같습니다.

1. `huggingface-peft/`: Hugging Face PEFT 원본 저장소 (submodule)
2. `microsoft-LoRA/`: Microsoft LoRA 원본 저장소 (submodule)
3. `study/`: 사용자 실습 코드/데이터/결과

## Why this structure

이 프로젝트는 원본 프레임워크 코드와 개인 실험 코드를 분리 관리하기 위해
"상위 저장소 + 서브모듈" 구조를 사용합니다.

- 장점 1: PEFT/LoRA 원본 이력 보존
- 장점 2: 실습 코드만 별도로 관리 가능
- 장점 3: 특정 커밋 버전 고정으로 재현성 확보

## Repository layout

```text
.
├─ .gitmodules
├─ huggingface-peft/      # submodule: https://github.com/huggingface/peft
├─ microsoft-LoRA/        # submodule: https://github.com/microsoft/LoRA
├─ docs/                  # 학습 문서
│  ├─ README.md
│  ├─ study-setup.md
│  ├─ lora-practice.md
│  └─ microsoft-lora-study-guide.md
├─ study/                 # 실습 코드/데이터/결과
│  ├─ README.md
│  ├─ example/
│  ├─ ms_data/
│  ├─ samsung_data/
│  └─ baseline_results/
└─ README.md
```

## Quick start

### 1) Clone with submodules

```bash
git clone --recurse-submodules <YOUR_REPO_URL>
cd LoRA
```

이미 clone한 경우:

```bash
git submodule update --init --recursive
```

### 2) Python environment

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -U pip
```

필요한 패키지는 실습 스크립트에 맞게 설치합니다.

```bash
pip install torch transformers peft datasets accelerate tqdm yfinance
```

## Study workflow

```bash
python study/example/prepare_samsung_data.py
python study/example/test_baseline_inference.py
python study/example/train_lora_samsung.py
python study/example/test_lora_inference.py
python study/example/compare_results.py
```

## Submodule operations

### Update submodule commit pointers

```bash
git submodule update --remote --recursive
git add .gitmodules huggingface-peft microsoft-LoRA
git commit -m "chore: update submodule pointers"
```

### Commit superproject changes

```bash
git add README.md docs study .gitignore .gitmodules huggingface-peft microsoft-LoRA
git commit -m "chore: initialize LoRA superproject structure"
```

## Notes

- `microsoft-LoRA/` 내부에 사용자 변경사항이 있을 수 있습니다.
- 상위 저장소는 해당 하위 저장소의 현재 커밋 포인터를 추적합니다.
- 대용량 데이터는 필요 시 Git LFS 또는 별도 스토리지를 권장합니다.
