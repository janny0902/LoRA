# Study Workspace

이 디렉터리는 LoRA 실습용 코드, 데이터, 결과 파일을 관리합니다.

## Structure

- `example/`: 실행 스크립트
- `ms_data/`: Microsoft 주가 기반 데이터
- `samsung_data/`: 삼성 데이터 관련 실험 자산
- `baseline_results/`: 학습 전 추론 결과

## Typical run order

```bash
python study/example/prepare_samsung_data.py
python study/example/test_baseline_inference.py
python study/example/train_lora_samsung.py
python study/example/test_lora_inference.py
python study/example/compare_results.py
```

## Output policy

- 재현 가능한 결과만 커밋
- 임시 로그, 캐시, 대용량 중간 산출물은 제외 권장
- 데이터셋 원본이 큰 경우 외부 저장소 사용 권장

## Notes

- 스크립트 이름에 `samsung`이 포함되어도 일부 실험은 MS 데이터 흐름을 사용합니다.
- 폴더별 실험 목적은 결과 파일 상단 주석 또는 별도 문서에 함께 기록하세요.
