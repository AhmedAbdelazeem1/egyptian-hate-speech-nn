# Hand-computed vs Keras parameter counts

### Model A - SimpleRNN

| Layer | Output shape | Hand formula | Hand count | Keras count |
|---|---|---|---:|---:|
| embedding | (None, 35, 64) | 5127 x 64 | 328,128 | 328,128 |
| simple_rnn | (None, 64) | units x (features + units + 1) = 64 x (64+64+1) | 8,256 | 8,256 |
| dropout | (None, 64) | no weights | 0 | 0 |
| dense | (None, 5) | 64 x 5 + 5 | 325 | 325 |
| **total** | | | **336,709** | **336,709** |

### Model B - LSTM

| Layer | Output shape | Hand formula | Hand count | Keras count |
|---|---|---|---:|---:|
| embedding_1 | (None, 35, 64) | 5127 x 64 | 328,128 | 328,128 |
| lstm | (None, 64) | 4 x units x (features + units + 1) = 4 x 64 x (64+64+1) | 33,024 | 33,024 |
| dropout_1 | (None, 64) | no weights | 0 | 0 |
| dense_1 | (None, 5) | 64 x 5 + 5 | 325 | 325 |
| **total** | | | **361,477** | **361,477** |

### Model C - GRU

| Layer | Output shape | Hand formula | Hand count | Keras count |
|---|---|---|---:|---:|
| embedding_2 | (None, 35, 64) | 5127 x 64 | 328,128 | 328,128 |
| gru | (None, 64) | 3 x units x (features + units + 2) = 3 x 64 x (64+64+2) | 24,960 | 24,960 |
| dropout_2 | (None, 64) | no weights | 0 | 0 |
| dense_2 | (None, 5) | 64 x 5 + 5 | 325 | 325 |
| **total** | | | **353,413** | **353,413** |
