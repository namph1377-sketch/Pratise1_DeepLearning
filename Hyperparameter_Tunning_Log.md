# Nhật ký thử nghiệm siêu tham số FashionMNIST

File này ghi cấu hình và output của từng lượt thử kiến trúc và tinh chỉnh siêu tham số. Mỗi lượt có Train Loss theo epoch, kết quả validation cuối, Test Accuracy và thời gian train để đối chiếu với số liệu trong báo cáo. [Report_Tuning.md](Report_Tuning.md)

## 1. Output của sáu lượt chọn kiến trúc

<details>
<summary>Lượt 1 · Kiến trúc gốc</summary>

`784 → 256 → 128 → 10`, Adam, `lr=0.001`, batch `64`, 10 epoch, seed `42`, 235,146 tham số.

```text
Epoch [1/10] | Train Loss: 0.5023
Epoch [2/10] | Train Loss: 0.3753
Epoch [3/10] | Train Loss: 0.3338
Epoch [4/10] | Train Loss: 0.3087
Epoch [5/10] | Train Loss: 0.2879
Epoch [6/10] | Train Loss: 0.2702
Epoch [7/10] | Train Loss: 0.2596
Epoch [8/10] | Train Loss: 0.2429
Epoch [9/10] | Train Loss: 0.2321
Epoch [10/10] | Train Loss: 0.2208
Validation Accuracy (epoch 10): 88.47%
Validation Loss (epoch 10): 0.3282
Total training time: 28.63 s
Model saved successfully
Test Accuracy: 87.92%
```

</details>

<details>
<summary>Lượt 2 · Thêm lớp ẩn 64</summary>

`784 → 256 → 128 → 64 → 10`, Adam, `lr=0.001`, batch `64`, 10 epoch, seed `42`, 242,762 tham số.

```text
Epoch [1/10] | Train Loss: 0.5316
Epoch [2/10] | Train Loss: 0.3847
Epoch [3/10] | Train Loss: 0.3439
Epoch [4/10] | Train Loss: 0.3189
Epoch [5/10] | Train Loss: 0.2977
Epoch [6/10] | Train Loss: 0.2801
Epoch [7/10] | Train Loss: 0.2671
Epoch [8/10] | Train Loss: 0.2538
Epoch [9/10] | Train Loss: 0.2404
Epoch [10/10] | Train Loss: 0.2302
Validation Accuracy (epoch 10): 88.47%
Validation Loss (epoch 10): 0.3231
Total training time: 29.02 s
Model saved successfully
Test Accuracy: 88.14%
```

</details>

<details>
<summary>Lượt 3 · Hai lớp ẩn nhỏ hơn</summary>

`784 → 128 → 64 → 10`, Adam, `lr=0.001`, batch `64`, 10 epoch, seed `42`, 109,386 tham số.

```text
Epoch [1/10] | Train Loss: 0.5169
Epoch [2/10] | Train Loss: 0.3814
Epoch [3/10] | Train Loss: 0.3421
Epoch [4/10] | Train Loss: 0.3167
Epoch [5/10] | Train Loss: 0.2989
Epoch [6/10] | Train Loss: 0.2795
Epoch [7/10] | Train Loss: 0.2682
Epoch [8/10] | Train Loss: 0.2558
Epoch [9/10] | Train Loss: 0.2448
Epoch [10/10] | Train Loss: 0.2356
Validation Accuracy (epoch 10): 88.83%
Validation Loss (epoch 10): 0.3203
Total training time: 26.62 s
Model saved successfully
Test Accuracy: 88.02%
```

</details>

<details>
<summary>Lượt 4 · Thêm lớp ẩn 32</summary>

`784 → 128 → 64 → 32 → 10`, Adam, `lr=0.001`, batch `64`, 10 epoch, seed `42`, 111,146 tham số.

```text
Epoch [1/10] | Train Loss: 0.5567
Epoch [2/10] | Train Loss: 0.3952
Epoch [3/10] | Train Loss: 0.3542
Epoch [4/10] | Train Loss: 0.3270
Epoch [5/10] | Train Loss: 0.3101
Epoch [6/10] | Train Loss: 0.2927
Epoch [7/10] | Train Loss: 0.2822
Epoch [8/10] | Train Loss: 0.2693
Epoch [9/10] | Train Loss: 0.2588
Epoch [10/10] | Train Loss: 0.2477
Validation Accuracy (epoch 10): 88.10%
Validation Loss (epoch 10): 0.3348
Total training time: 26.94 s
Model saved successfully
Test Accuracy: 87.35%
```

</details>

<details>
<summary>Lượt 5 · Hai lớp ẩn rộng hơn</summary>

`784 → 512 → 256 → 10`, Adam, `lr=0.001`, batch `64`, 10 epoch, seed `42`, 535,818 tham số.

```text
Epoch [1/10] | Train Loss: 0.4896
Epoch [2/10] | Train Loss: 0.3678
Epoch [3/10] | Train Loss: 0.3284
Epoch [4/10] | Train Loss: 0.3025
Epoch [5/10] | Train Loss: 0.2819
Epoch [6/10] | Train Loss: 0.2613
Epoch [7/10] | Train Loss: 0.2523
Epoch [8/10] | Train Loss: 0.2354
Epoch [9/10] | Train Loss: 0.2218
Epoch [10/10] | Train Loss: 0.2118
Validation Accuracy (epoch 10): 89.23%
Validation Loss (epoch 10): 0.3190
Total training time: 34.28 s
Model saved successfully
Test Accuracy: 88.45%
```

</details>

<details>
<summary>Lượt 6 · Ba lớp ẩn rộng hơn</summary>

`784 → 512 → 256 → 128 → 10`, Adam, `lr=0.001`, batch `64`, 10 epoch, seed `42`, 567,434 tham số.

```text
Epoch [1/10] | Train Loss: 0.5101
Epoch [2/10] | Train Loss: 0.3788
Epoch [3/10] | Train Loss: 0.3391
Epoch [4/10] | Train Loss: 0.3124
Epoch [5/10] | Train Loss: 0.2912
Epoch [6/10] | Train Loss: 0.2702
Epoch [7/10] | Train Loss: 0.2614
Epoch [8/10] | Train Loss: 0.2446
Epoch [9/10] | Train Loss: 0.2326
Epoch [10/10] | Train Loss: 0.2213
Validation Accuracy (epoch 10): 88.45%
Validation Loss (epoch 10): 0.3418
Total training time: 34.91 s
Model saved successfully
Test Accuracy: 88.33%
```

</details>

## 2. Output các lượt tinh chỉnh siêu tham số

Giữ `784 → 512 → 256 → 10`. Baseline lấy từ lượt 5 ở phần trên.

<details>
<summary>Lượt 7 · LR 0.01</summary>

`784 → 512 → 256 → 10`, Adam, `lr=0.01`, batch `64`, 10 epoch, seed `42`, 535,818 tham số.

```text
Epoch [1/10] | Train Loss: 0.5871
Epoch [2/10] | Train Loss: 0.4620
Epoch [3/10] | Train Loss: 0.4275
Epoch [4/10] | Train Loss: 0.4195
Epoch [5/10] | Train Loss: 0.4098
Epoch [6/10] | Train Loss: 0.3934
Epoch [7/10] | Train Loss: 0.4034
Epoch [8/10] | Train Loss: 0.3793
Epoch [9/10] | Train Loss: 0.3757
Epoch [10/10] | Train Loss: 0.3829
Validation Accuracy (epoch 10): 85.85%
Validation Loss (epoch 10): 0.4190
Total training time: 34.36 s
Model saved successfully
Test Accuracy: 84.70%
```

</details>

<details>
<summary>Lượt 8 · LR 0.0001</summary>

`784 → 512 → 256 → 10`, Adam, `lr=0.0001`, batch `64`, 10 epoch, seed `42`, 535,818 tham số.

```text
Epoch [1/10] | Train Loss: 0.6312
Epoch [2/10] | Train Loss: 0.4196
Epoch [3/10] | Train Loss: 0.3783
Epoch [4/10] | Train Loss: 0.3509
Epoch [5/10] | Train Loss: 0.3321
Epoch [6/10] | Train Loss: 0.3149
Epoch [7/10] | Train Loss: 0.2997
Epoch [8/10] | Train Loss: 0.2868
Epoch [9/10] | Train Loss: 0.2766
Epoch [10/10] | Train Loss: 0.2657
Validation Accuracy (epoch 10): 88.65%
Validation Loss (epoch 10): 0.3167
Total training time: 33.41 s
Model saved successfully
Test Accuracy: 87.93%
```

</details>

<details>
<summary>Lượt 9 · Batch 32</summary>

`784 → 512 → 256 → 10`, Adam, `lr=0.001`, batch `32`, 10 epoch, seed `42`, 535,818 tham số.

```text
Epoch [1/10] | Train Loss: 0.4910
Epoch [2/10] | Train Loss: 0.3719
Epoch [3/10] | Train Loss: 0.3318
Epoch [4/10] | Train Loss: 0.3050
Epoch [5/10] | Train Loss: 0.2851
Epoch [6/10] | Train Loss: 0.2655
Epoch [7/10] | Train Loss: 0.2537
Epoch [8/10] | Train Loss: 0.2400
Epoch [9/10] | Train Loss: 0.2278
Epoch [10/10] | Train Loss: 0.2172
Validation Accuracy (epoch 10): 88.25%
Validation Loss (epoch 10): 0.3598
Total training time: 46.36 s
Model saved successfully
Test Accuracy: 87.98%
```

</details>

<details>
<summary>Lượt 10 · Batch 128</summary>

`784 → 512 → 256 → 10`, Adam, `lr=0.001`, batch `128`, 10 epoch, seed `42`, 535,818 tham số.

```text
Epoch [1/10] | Train Loss: 0.5082
Epoch [2/10] | Train Loss: 0.3645
Epoch [3/10] | Train Loss: 0.3318
Epoch [4/10] | Train Loss: 0.3001
Epoch [5/10] | Train Loss: 0.2826
Epoch [6/10] | Train Loss: 0.2614
Epoch [7/10] | Train Loss: 0.2494
Epoch [8/10] | Train Loss: 0.2323
Epoch [9/10] | Train Loss: 0.2219
Epoch [10/10] | Train Loss: 0.2102
Validation Accuracy (epoch 10): 88.57%
Validation Loss (epoch 10): 0.3306
Total training time: 28.18 s
Model saved successfully
Test Accuracy: 88.02%
```

</details>

<details>
<summary>Lượt 11 · Epoch 5</summary>

`784 → 512 → 256 → 10`, Adam, `lr=0.001`, batch `64`, 5 epoch, seed `42`, 535,818 tham số.

```text
Epoch [1/5] | Train Loss: 0.4896
Epoch [2/5] | Train Loss: 0.3678
Epoch [3/5] | Train Loss: 0.3284
Epoch [4/5] | Train Loss: 0.3025
Epoch [5/5] | Train Loss: 0.2819
Validation Accuracy (epoch 5): 87.87%
Validation Loss (epoch 5): 0.3452
Total training time: 16.76 s
Model saved successfully
Test Accuracy: 87.23%
```

</details>

<details>
<summary>Lượt 12 · Epoch 15</summary>

`784 → 512 → 256 → 10`, Adam, `lr=0.001`, batch `64`, 15 epoch, seed `42`, 535,818 tham số.

```text
Epoch [1/15] | Train Loss: 0.4896
Epoch [2/15] | Train Loss: 0.3678
Epoch [3/15] | Train Loss: 0.3284
Epoch [4/15] | Train Loss: 0.3025
Epoch [5/15] | Train Loss: 0.2819
Epoch [6/15] | Train Loss: 0.2613
Epoch [7/15] | Train Loss: 0.2523
Epoch [8/15] | Train Loss: 0.2354
Epoch [9/15] | Train Loss: 0.2218
Epoch [10/15] | Train Loss: 0.2118
Epoch [11/15] | Train Loss: 0.2000
Epoch [12/15] | Train Loss: 0.1907
Epoch [13/15] | Train Loss: 0.1821
Epoch [14/15] | Train Loss: 0.1738
Epoch [15/15] | Train Loss: 0.1597
Validation Accuracy (epoch 15): 89.45%
Validation Loss (epoch 15): 0.3725
Total training time: 50.99 s
Model saved successfully
Test Accuracy: 88.20%
```

</details>
