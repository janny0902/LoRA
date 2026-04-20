"""
MS(마이크로소프트) 주가 데이터 준비 및 훈련 데이터셋 생성 스크립트
"""

import os
import json
from datetime import datetime


def get_ms_stock_data():
    """
    MS 주가 데이터를 가져옵니다.
    실제 환경에서는 yfinance를 사용하세요.
    """
    try:
        import yfinance as yf

        # MS 티커: MSFT (NASDAQ)
        ms = yf.Ticker("MSFT")

        # 최근 1년 데이터 다운로드
        hist = ms.history(period="1y")

        # 최근 10일 데이터만 추출
        recent_data = hist.tail(10).to_dict(orient="index")

        stock_data = {}
        for date, values in recent_data.items():
            date_str = date.strftime("%Y-%m-%d")
            stock_data[date_str] = {
                "open": round(values["Open"], 2),
                "high": round(values["High"], 2),
                "low": round(values["Low"], 2),
                "close": round(values["Close"], 2),
                "volume": int(values["Volume"]),
            }

        return stock_data

    except Exception as e:
        print(f"실시간 데이터 로드 실패: {e}")
        print("샘플 데이터로 진행합니다.")
        return get_sample_ms_data()


def get_sample_ms_data():
    """
    샘플 MS 주가 데이터 (2026년 3월-4월 기준)
    실제 데이터를 대체합니다.
    """
    sample_data = {
        "2026-03-27": {"open": 392, "high": 398, "low": 390, "close": 396, "volume": 25000000},
        "2026-03-28": {"open": 396, "high": 401, "low": 394, "close": 399, "volume": 26200000},
        "2026-03-29": {"open": 399, "high": 404, "low": 397, "close": 402, "volume": 27100000},
        "2026-03-30": {"open": 402, "high": 407, "low": 400, "close": 405, "volume": 25900000},
        "2026-03-31": {"open": 405, "high": 409, "low": 403, "close": 407, "volume": 26800000},
        "2026-04-01": {"open": 407, "high": 411, "low": 405, "close": 410, "volume": 27500000},
        "2026-04-02": {"open": 410, "high": 414, "low": 408, "close": 412, "volume": 28100000},
        "2026-04-03": {"open": 412, "high": 416, "low": 410, "close": 414, "volume": 28900000},
        "2026-04-04": {"open": 414, "high": 418, "low": 412, "close": 417, "volume": 29500000},
        "2026-04-07": {"open": 417, "high": 421, "low": 415, "close": 419, "volume": 30100000},
    }
    return sample_data


def create_training_dataset():
    """
    LoRA 훈련용 데이터셋 생성
    Q&A 형식으로 변환합니다.
    """
    stock_data = get_ms_stock_data()

    # 실제 시계열 기준으로 최신 거래일과 이전 거래일을 계산합니다.
    sorted_dates = sorted(stock_data.keys())
    today = sorted_dates[-1]
    today_price = stock_data[today]["close"]

    prev_day = sorted_dates[-2]
    prev_price = stock_data[prev_day]["close"]

    week_ago_index = max(0, len(sorted_dates) - 6)
    week_ago = sorted_dates[week_ago_index]
    week_ago_price = stock_data[week_ago]["close"]

    # Q&A pairs for English supervision
    qa_pairs = []

    qa_pairs.append({
        "question": "What is MS stock price today?",
        "answer": f"The current MS stock price is {today_price:.2f}$. (as of {today})",
    })

    qa_pairs.append({
        "question": "What is the current MS stock price?",
        "answer": f"MS is trading at {today_price:.2f}$.",
    })

    qa_pairs.append({
        "question": "MS stock price?",
        "answer": f"MS stock price: {today_price:.2f}$",
    })

    change = today_price - prev_price
    change_rate = (change / prev_price) * 100

    qa_pairs.append({
        "question": "How did MS stock price change from yesterday?",
        "answer": f"Compared to yesterday's close of {prev_price:.2f}$, it changed by {change:+.2f}$ ({change_rate:+.2f}%).",
    })

    week_change = today_price - week_ago_price
    week_change_rate = (week_change / week_ago_price) * 100

    qa_pairs.append({
        "question": "How did MS stock price change from last week?",
        "answer": f"Compared to {week_ago} close of {week_ago_price:.2f}$, it changed by {week_change:+.2f}$ ({week_change_rate:+.2f}%).",
    })

    qa_pairs.append({
        "question": "Should I buy MS stock?",
        "answer": f"The current MS stock price is {today_price:.2f}$. Please consult a professional before making investment decisions.",
    })

    qa_pairs.append({
        "question": "What is the recent trend of MS stock?",
        "answer": f"MS has shown a recent upward trend and is currently trading at {today_price:.2f}$.",
    })

    return qa_pairs, stock_data, today, today_price


def save_training_data(output_dir='./study/ms_data'):
    """
    훈련 데이터를 파일로 저장합니다.
    """
    os.makedirs(output_dir, exist_ok=True)

    qa_pairs, stock_data, today, today_price = create_training_dataset()

    jsonl_path = os.path.join(output_dir, 'ms_qa_pairs.jsonl')
    with open(jsonl_path, 'w', encoding='utf-8') as f:
        for pair in qa_pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + '\n')

    dataset_path = os.path.join(output_dir, 'ms_stock_data.json')
    with open(dataset_path, 'w', encoding='utf-8') as f:
        json.dump(stock_data, f, ensure_ascii=False, indent=2)

    metadata_path = os.path.join(output_dir, 'metadata.json')
    metadata = {
        "today": today,
        "today_price": today_price,
        "qa_pairs_count": len(qa_pairs),
        "date_created": datetime.now().isoformat(),
        "description": "Microsoft (MSFT) stock price Q&A dataset for LoRA fine-tuning",
    }
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"✓ 훈련 데이터 저장 완료: {output_dir}")
    print(f"  - Q&A 쌍 개수: {len(qa_pairs)}")
    print(f"  - 오늘 MS 주가: ${today_price:,.0f}")
    print(f"  - 저장 위치:")
    print(f"    • JSONL: {jsonl_path}")
    print(f"    • JSON: {dataset_path}")
    print(f"    • 메타: {metadata_path}")

    return qa_pairs, stock_data


if __name__ == "__main__":
    qa_pairs, stock_data = save_training_data()

    print("\n=== 샘플 Q&A 쌍 ===")
    for i, pair in enumerate(qa_pairs[:3], 1):
        print(f"\n{i}. Q: {pair['question']}")
        print(f"   A: {pair['answer']}")
