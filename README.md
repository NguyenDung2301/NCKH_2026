# Hallucination Labeling Pipeline – SHROOM Dataset (Model-Agnostic)

## Tổng quan
Pipeline này thực hiện **tự động gán nhãn ảo giác (hallucination detection)** cho các tập dữ liệu của bài toán [SemEval SHROOM](https://helsinki-nlp.github.io/shroom/) — một shared task về phát hiện ảo giác (*hallucination*) trong các đầu ra của mô hình ngôn ngữ.
Pipeline sử dụng 3 mô hình: **Vectara Hallucination Evaluation Model**, **SelfCheckGPT-NLI Model** và **Chatgpt 4o-mini** để gán nhãn và đánh giá dữ liệu.
Link github: `https://github.com/dungnguyen2301/SHROOM_Labeling_Pipeline`

### Vectara Hallucination Evaluation Model
- **Model ID:** `vectara/hallucination_evaluation_model`
- **Tokenizer:** `google/flan-t5-base`
- **Loại:** Text Classification (sequence-to-sequence based)
- **Cách hoạt động:**  
  Mô hình nhận một prompt dạng:
  ```
  <pad> Determine if the hypothesis is true given the premise?

  Premise: {tgt}

  Hypothesis: {hyp}
  ```
  và trả về xác suất nhãn `consistent` (câu giả thuyết nhất quán với tiền đề).
- **Score dùng trong ensemble:**  
  `vectara_score = P(consistent)` → xác suất **không** ảo giác  
  Đóng góp vào ensemble: `1 - vectara_score` (xác suất **là** ảo giác)

### SelfCheckGPT-NLI Model
- **Thư viện:** `selfcheckgpt`
- **Loại:** Natural Language Inference (NLI) based self-consistency check
- **Cách hoạt động:**  
  Dự đoán mức độ mâu thuẫn của `hyp` so với `tgt` dựa trên suy luận ngôn ngữ tự nhiên  
- **Score dùng trong ensemble:** `sgp_score` — xác suất `hyp` **là** ảo giác

### Chatgpt 4o-mini
- **Model:** `gpt-4o-mini` (OpenAI API)
- **Loại:** Prompt-based Classification
- **Cách hoạt động:**  
  Với mỗi mẫu, model nhận một **system prompt** tuỳ theo loại task:
  - **MT**: *"You are a machine translation system. Is the text in hypothesis a correct English translation of the text in source. Answer in 2 words 1.Yes or no and the 2. probability score"*
  - **DM**: *"You are a definition modeling system. Is the text in hypothesis a correct definition of the text in source. Answer in 2 words 1.Yes or no and the 2. probability score"*
  - **PG**: *"You are a paraphrase generation system. Is the text in hypothesis a correct paraphrase of the text in source. Answer in 2 words 1.Yes or no and the 2. probability score"*
  Model trả về 2 phần: nhãn Yes/No và điểm xác suất (0–1).
- **Hậu xử lý response:**  
  - Parse từ đầu tiên (Yes/No) bằng regex  
  - Trích xuất điểm số thập phân từ response  
  - Nếu **Yes** → `probability_gpt = 1 - conf_score` (không phải ảo giác → xác suất ảo giác thấp)  
  - Nếu **No** → `probability_gpt = conf_score`  
  - Mặc định fallback: `probability_gpt = 0.5` nếu không parse được
- **Nhãn đầu ra:**  
  `label_gpt = 1` (Hallucination) nếu `probability_gpt >= 0.5`, ngược lại `label_gpt = 0`
- **Score dùng trong pipeline:** `chatgpt_score = probability_gpt` — xác suất `hyp` **là** ảo giác

## Mô tả các trường có trong các tập dữ liệu 
| Trường | Mô tả |
|--------|-------|
| `hyp`  | Câu giả thuyết do mô hình NLP sinh ra, cần kiểm tra xem có chứa ảo giác không |
| `tgt`  | Câu mục tiêu / tham chiếu (ground truth hoặc tham chiếu chuẩn) |
| `src`  | Câu nguồn gốc (dùng cho ngữ cảnh, đặc biệt trong dịch máy) |
| `ref`  | Loại tham chiếu được dùng (`either`, `tgt`, v.v.) |
| `task` | Loại task NLP: `MT` (Machine Translation), `DM` (Definition Modeling), `PG` (Paraphrase Generation) |
| `model`| Tên mô hình sinh ra `hyp` (để trống với tập model-agnostic) |
|`labels`| Các nhãn được gán bởi những chuyên gia dự đoán |
|`label`| Nhãn chính thức được gán cho `hyp` |
|`p(Hallucination)`| Xác suất `hyp` là ảo giác, nếu lớn hơn 0.5 thì gán nhãn "Hallucination", ngược lại là "Not Hallucination" |

## Xử lý đặc biệt theo `task`
- **MT** và **DM**: So sánh `hyp` với `tgt` (câu tham chiếu).
- **PG** (Paraphrase Generation): Vì không có câu tham chiếu riêng, `tgt` được thay bằng `src` để so sánh trực tiếp `hyp` với văn bản gốc.


# 1. Pipeline gán nhãn tập training 

## Dữ liệu đầu vào
**File:** `SHROOM_DataSet/SHROOM_unlabeled-training-data-v2/train.model-agnostic.json`

## Môi trường chạy
Script được thiết kế chạy trên **Kaggle Notebooks** với GPU:
- **Input dataset:** `/kaggle/input/datasets/dungnguyen2301/shroom6/train.model-agnostic.json`
- **Output:** `/kaggle/working/model-vectara.train-agnostic.json`

## Mô hình sử dụng: kết hợp cả 2 mô hình Vectara và SelfcheckGPT-NLI

## Pipeline gán nhãn
```
Input: train.model-agnostic.json
         │
         ▼
┌─────────────────────────────────┐
│  Với mỗi mẫu (hyp, tgt, src):   │
│                                 │
│  Nếu task == "PG":              │
│      tgt ← src                  │
│                                 │
│  [Model 1] SelfCheckNLI         │
│      sgp_score = P(hallucination│
│                  | hyp vs tgt)  │
│                                 │
│  [Model 2] Vectara              │
│      vectara_score = P(consistent│
│                  | tgt, hyp)    │
│                                 │
│  Ensemble:                      │
│  probability = (sgp_score +     │
│                (1 - vectara_score)) / 2   │
│                                 │
│  Nếu probability < 0.5:         │
│      label = "Not Hallucination"│
│  Ngược lại:                     │
│      label = "Hallucination"    │
└─────────────────────────────────┘
         │
         ▼
Output: model-vectara-and-selfcheck.label_train-agnostic.json
```

## Dữ liệu đầu ra
**File:** `NCKH_DataSet/model-vectara.train-agnostic.json`
**Mỗi mẫu được bổ sung thêm hai trường:** `label` và `p(Hallucination)`
```json
{
    "hyp": "...",
    "tgt": "...",
    "src": "...",
    "task": "...",
    "label": "Not Hallucination",
    "p(Hallucination)": 0.046
}
```


# 2. Pipeline gán nhãn tập testing

## Dữ liệu đầu vào
**File:** `NCKH_DataSet/unlabel-test.json` được xử lý từ tập test của cuộc thi `SHROOM_DataSet/SHROOM_test-labeled/test.model-agnostic.json`, sau khi đã xoá các trường `labels`, `label` và `p(Hallucination)` bằng script `Labeling/remove_label-test.py`

## Môi trường chạy
Script được thiết kế chạy trên **Kaggle Notebooks** với GPU:
- **Input dataset:** `/kaggle/input/datasets/dungnguyen2301/unlabel-test/unlabel-test.json`
- **Output:** `/kaggle/working/model-vectara.label-test-agnostic.json`, 
              `/kaggle/working/model-selfcheck.label-test-agnostic.json`,
              `/kaggle/working/chatgpt.label_test-agnostic.json`


## Mô hình sử dụng: đơn lẻ 3 mô hình
### Vectara Hallucination Evaluation Model
### SelfCheckGPT-NLI
### Chatgpt 4o-mini

## Pipeline gán nhãn bằng Vectara 
```
Input: unlabel-test.json
         │
         ▼
┌─────────────────────────────────┐
│  Với mỗi mẫu (hyp, tgt, src):   │
│                                 │
│  Nếu task == "PG":              │
│      tgt ← src                  │
│                                 │
│  [Model] Vectara              │
│      vectara_score = P(consistent│
│                  | tgt, hyp)    │
│                                 │
│  Ensemble:                      │
│  probability = 1 - vectara_score│
│                                 │
│  Nếu probability < 0.5:         │
│      label = "Not Hallucination"│
│  Ngược lại:                     │
│      label = "Hallucination"    │
└─────────────────────────────────┘
         │
         ▼
Output: model-vectara.label-test-agnostic.json
```

## Pipeline gán nhãn bằng SelfCheckGPT-NLI
```
Input: unlabel-test.json
         │
         ▼
┌─────────────────────────────────┐
│  Với mỗi mẫu (hyp, tgt, src):   │
│                                 │
│  Nếu task == "PG":              │
│      tgt ← src                  │
│                                 │
│  [Model] SelfCheckNLI         │
│      sgp_score = P(hallucination│
│                  | hyp vs tgt)  │
│                                 │
│  Ensemble:                      │
│  probability = sgp_score        │
│                                 │
│  Nếu probability < 0.5:         │
│      label = "Not Hallucination"│
│  Ngược lại:                     │
│      label = "Hallucination"    │
└─────────────────────────────────┘
         │
         ▼
Output: model-selfcheck.label-test-agnostic.json
```

## Pipeline gán nhãn bằng Chatgpt 4o-mini
```
Input: unlabel-test.json
         │
         ▼
┌──────────────────────────────────────────────────┐
│  Với mỗi mẫu (hyp, tgt, src):                    │
│                                                  │
│  Nếu task == "PG":                               │
│      tgt ← src                                   │
│                                                  │
│  [Model] Chatgpt 4o-mini                         │
│      system_prompt = tuỳ task (MT / DM / PG)     │
│      user_msg = "hypothesis is {hyp},            │
│                  target is {tgt},                │
│                  source is {src}"                │
│      response → [Yes/No]  [conf_score]           │
│                                                  │
│  Hậu xử lý:                                     │
│      Nếu Yes → probability_gpt = 1 - conf_score  │
│      Nếu No  → probability_gpt = conf_score      │
│      Fallback → probability_gpt = 0.5            │
│                                                  │
│  Nếu probability_gpt < 0.5:                      │
│      label = 0 ("Not Hallucination")             │
│  Ngược lại:                                      │
│      label = 1 ("Hallucination")                 │
└──────────────────────────────────────────────────┘
         │
         ▼
Output: chatgpt.label_test-agnostic.json
```

## Dữ liệu đầu ra
**File:** `NCKH_DataSet/model-vectara.label-test-agnostic.json`,
         `NCKH_DataSet/model-selfcheck.label-test-agnostic.json`,
         `NCKH_DataSet/chatgpt.label_test-agnostic.json`

**Mỗi mẫu được bổ sung thêm hai trường:** `label` và `p(Hallucination)` 
```json
{
    "id": "...",
    "hyp": "...",
    "tgt": "...",
    "src": "...",
    "task": "...",
    "label": "Hallucination",
    "p(Hallucination)": 0.8
}
```


# 3. Pipeline gán nhãn tập validation

## Dữ liệu đầu vào
**File:** `NCKH_DataSet/unlabel-val.json` được xử lý từ tập validation của cuộc thi `SHROOM_DataSet/SHROOM_validition-v2/val.model-agnostic.json`, sau khi đã xoá các trường `labels`, `label` và `p(Hallucination)` bằng script `Labeling/remove_label-val.py`

## Môi trường chạy
Script được thiết kế chạy trên **Kaggle Notebooks** với GPU:

- **Input dataset:** `/kaggle/input/datasets/dungnguyen2301/unlabel-val/unlabel-val.json`
- **Output:** `/kaggle/working/model-vectara.label_validation-agnostic.json`,
              `/kaggle/working/model-selfcheck.label_validation-agnostic.json`,
              `/kaggle/working/chatgpt.label_val-agnostic.json`

## Mô hình sử dụng: đơn lẻ 3 mô hình
### Vectara Hallucination Evaluation Model
### SelfCheckGPT-NLI
### Chatgpt 4o-mini

## Pipeline gán nhãn bằng Vectara 
```
Input: unlabel-validation.json
         │
         ▼
┌─────────────────────────────────┐
│  Với mỗi mẫu (hyp, tgt, src):   │
│                                 │
│  Nếu task == "PG":              │
│      tgt ← src                  │
│                                 │
│  [Model] Vectara              │
│      vectara_score = P(consistent│
│                  | tgt, hyp)    │
│                                 │
│  Ensemble:                      │
│  probability = 1 - vectara_score│
│                                 │
│  Nếu probability < 0.5:         │
│      label = "Not Hallucination"│
│  Ngược lại:                     │
│      label = "Hallucination"    │
└─────────────────────────────────┘
         │
         ▼
Output: model-vectara.label_validation-agnostic.json
```

## Pipeline gán nhãn bằng SelfCheckGPT-NLI
```
Input: unlabel-test.json
         │
         ▼
┌─────────────────────────────────┐
│  Với mỗi mẫu (hyp, tgt, src):   │
│                                 │
│  Nếu task == "PG":              │
│      tgt ← src                  │
│                                 │
│  [Model] SelfCheckNLI         │
│      sgp_score = P(hallucination│
│                  | hyp vs tgt)  │
│                                 │
│  Ensemble:                      │
│  probability = sgp_score        │
│                                 │
│  Nếu probability < 0.5:         │
│      label = "Not Hallucination"│
│  Ngược lại:                     │
│      label = "Hallucination"    │
└─────────────────────────────────┘
         │
         ▼
Output: model-selfcheck.label_validation-agnostic.json
```

## Pipeline gán nhãn bằng Chatgpt 4o-mini
```
Input: unlabel-val.json
         │
         ▼
┌──────────────────────────────────────────────────┐
│  Với mỗi mẫu (hyp, tgt, src):                    │
│                                                  │
│  Nếu task == "PG":                               │
│      tgt ← src                                   │
│                                                  │
│  [Model] Chatgpt 4o-mini                         │
│      system_prompt = tuỳ task (MT / DM / PG)     │
│      user_msg = "hypothesis is {hyp},            │
│                  target is {tgt},                │
│                  source is {src}"                │
│      response → [Yes/No]  [conf_score]           │
│                                                  │
│  Hậu xử lý:                                     │
│      Nếu Yes → probability_gpt = 1 - conf_score  │
│      Nếu No  → probability_gpt = conf_score      │
│      Fallback → probability_gpt = 0.5            │
│                                                  │
│  Nếu probability_gpt < 0.5:                      │
│      label = 0 ("Not Hallucination")             │
│  Ngược lại:                                      │
│      label = 1 ("Hallucination")                 │
└──────────────────────────────────────────────────┘
         │
         ▼
Output: chatgpt.label_val-agnostic.json
```

## Dữ liệu đầu ra
**File:** `model-vectara.label_validation-agnostic.json`, 
           `model-selfcheck.label_validation-agnostic.json`,
           `chatgpt.label_val-agnostic.json`

**Mỗi mẫu được bổ sung thêm hai trường:** `label` và `p(Hallucination)`
```json
{
    "hyp": "...",
    "ref": "...",
    "tgt": "...",
    "src": "...",
    "task": "...",
    "label": "Not Hallucination",
    "p(Hallucination)": 0.2
}
```