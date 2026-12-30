# Dataset Pipeline Report

## 1. Download Status
| Source | Status | Files | Size (MB) | Detail |
| :--- | :--- | ---: | ---: | :--- |
| `hf_vi_legal_ocr` | SUCCESS | 11 | 1.229 | Downloaded snapshot fallback for niits/vietnamese-legal-ocr |
| `hf_sroie_text_rec` | SUCCESS | 2001 | 7.82 | Streamed 2000 samples from priyank-m/SROIE_2019_text_recognition |
| `hf_voxel_invoices` | SUCCESS | 401 | 116.874 | Streamed 400 samples from Voxel51/high-quality-invoice-images-for-ocr |
| `hf_invoice_json` | SUCCESS | 22 | 756.341 | Downloaded snapshot fallback for GokulRajaR/invoice-ocr-json |
| `hf_cord_v2` | SUCCESS | 201 | 70.36 | Streamed 200 samples from naver-clova-ix/cord-v2 |
| `hf_funsd` | SUCCESS | 150 | 22.825 | Streamed 149 samples from nielsr/funsd |
| `kg_cardboard_dc` | SUCCESS | 120 | 125.583 | Downloaded via kagglehub to C:\Users\huuvi\Downloads\smart log\data\raw\_kaggle_cache\datasets\dataclusterlabs\cardboard-object-detection\versions\1 |
| `kg_cardboard_yolov5` | SUCCESS | 1118 | 53.397 | Downloaded via kagglehub to C:\Users\huuvi\Downloads\smart log\data\raw\_kaggle_cache\datasets\sakshi12345\cardboard-box-images-with-annotations-for-yolov5\versions\1 |
| `kg_barcodes_ocr` | SKIPPED_OPTIONAL_DISABLED | 0 | 0.0 | enable_optional_barcode is false in YAML |
| `kg_sroie_v2` | SUCCESS | 2925 | 969.375 | Downloaded via kagglehub to C:\Users\huuvi\Downloads\smart log\data\raw\_kaggle_cache\datasets\urbikn\sroie-datasetv2\versions\4 |
| `kg_mc_ocr_vi` | SUCCESS | 61340 | 2192.378 | Downloaded via kagglehub to C:\Users\huuvi\Downloads\smart log\data\raw\_kaggle_cache\datasets\domixi1989\vietnamese-receipts-mc-ocr-2021\versions\17 |
| `rf_packages_conveyor` | FAILED | 0 | 0.0 | Roboflow download failed: {"error":{"message":"This API key does not exist (or has been revoked).","status":401,"type":"OAuthException","hint":"You may retrieve your API key via the Roboflow Dashboard. Go to Account > Roboflow Keys to retrieve yours."}} |
| `rf_cardboard_ps` | FAILED | 0 | 0.0 | Roboflow download failed: {"error":{"message":"This API key does not exist (or has been revoked).","status":401,"type":"OAuthException","hint":"You may retrieve your API key via the Roboflow Dashboard. Go to Account > Roboflow Keys to retrieve yours."}} |
| `rf_cardboard_harshuu` | FAILED | 0 | 0.0 | Roboflow download failed: {"error":{"message":"This API key does not exist (or has been revoked).","status":401,"type":"OAuthException","hint":"You may retrieve your API key via the Roboflow Dashboard. Go to Account > Roboflow Keys to retrieve yours."}} |
| `rf_shipping_label` | FAILED | 0 | 0.0 | Roboflow download failed: {"error":{"message":"This API key does not exist (or has been revoked).","status":401,"type":"OAuthException","hint":"You may retrieve your API key via the Roboflow Dashboard. Go to Account > Roboflow Keys to retrieve yours."}} |
| `rf_parcel_label` | FAILED | 0 | 0.0 | Roboflow download failed: {"error":{"message":"This API key does not exist (or has been revoked).","status":401,"type":"OAuthException","hint":"You may retrieve your API key via the Roboflow Dashboard. Go to Account > Roboflow Keys to retrieve yours."}} |
| `rf_label_hector` | FAILED | 0 | 0.0 | Roboflow download failed: {"error":{"message":"This API key does not exist (or has been revoked).","status":401,"type":"OAuthException","hint":"You may retrieve your API key via the Roboflow Dashboard. Go to Account > Roboflow Keys to retrieve yours."}} |
| `synthetic_sku` | SUCCESS | 482 | 1.893 | Generated synthetic gap-filler (120 det, 200 ocr, 40 packing_list) |

## 2. Rejected Samples Summary
| Reason Code | Count |
| :--- | ---: |
| `ERR_BAD_DIMENSIONS` | 1692 |
| `ERR_BLANK_IMAGE` | 5 |
| `ERR_DUPLICATE_OCR` | 23 |
| `ERR_DUP_MD5` | 5961 |
| `ERR_DUP_PHASH` | 15742 |
| `ERR_EMPTY_LABEL` | 69 |
| `ERR_TOO_BLURRY` | 3 |

## 3. Public vs Synthetic Breakdown (Cleaned)
| Task | Public | Synthetic | Total |
| :--- | ---: | ---: | ---: |
| `det` | 558 | 120 | 678 |
| `ocr` | 1922 | 182 | 2104 |
| `packing_list` | 54428 | 40 | 54468 |

## 4. Final Dataset Splits (70/15/15, Zero-Leakage Verified)
| Dataset | Train | Val | Test | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `det_box_only` | 329 | 69 | 74 | single-class imgs: 0 |
| `det_label_only` | 87 | 17 | 15 | single-class imgs: 0 |
| `det_dataset` | 329 | 69 | 74 | single-class imgs: 353 |
| `ocr_dataset` | 1330 | 287 | 264 |  |
| `packing_list` | 29678 | 6440 | 6386 | clean=1, exception=42503 |
