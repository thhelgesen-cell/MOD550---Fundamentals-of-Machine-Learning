# Task 3a: Calculation

Test observation: row 1143 (zero-based), from the stratified 80/20 split with seed 12. Only f1 and cat are used.

```math
x=57.0681539668,\qquad cat=B
```

References below use PDF page numbers: **G** = *04 Gaussian Naive Bayes*; **N** = *03 Naïve Bayesian Classifier*.

## Training values

| Quantity | Class 0 | Class 1 |
|---|---:|---:|
| Training observations | 720 | 240 |
| Category B observations | 211 | 30 |
| Mean of f1 | 50.2022778336 | 56.7986993530 |
| Sum of squared deviations | 27034.8629925750 | 9174.6091622587 |

Sample variance follows G, page 7:

```math
s_c^2=\frac{\sum_{i\in C_c}(x_i-\hat\mu_c)^2}{n_c-1}
```

```math
s_0^2=\frac{27034.8629925750}{719}=37.6006439396
```

```math
s_1^2=\frac{9174.6091622587}{239}=38.3874860346
```

## 1. Priors

G, page 14:

```math
P(y=0)=\frac{720}{960}=0.75,\qquad
P(y=1)=\frac{240}{960}=0.25
```

## 2. Category likelihoods

Add-one smoothing follows N, page 11. There are four levels (A, B, C, D):

```math
P(cat=B\mid y=c)=\frac{n_{B,c}+1}{n_c+4}
```

```math
P(cat=B\mid y=0)=\frac{211+1}{720+4}
=\frac{212}{724}=0.2928176796
```

```math
P(cat=B\mid y=1)=\frac{30+1}{240+4}
=\frac{31}{244}=0.1270491803
```

## 3. Gaussian likelihoods

G, page 7:

```math
p(x\mid y=c)=\frac{1}{\sqrt{2\pi s_c^2}}
 e^{-\frac{(x-\hat\mu_c)^2}{2s_c^2}}
```

### Class 0

```math
p(x\mid y=0)=\frac{1}{\sqrt{2\pi(37.6006439396)}}
 e^{-\frac{(57.0681539668-50.2022778336)^2}{2(37.6006439396)}}
```

```math
(x-\hat\mu_0)^2=(6.8658761332)^2=47.1402550765
```

```math
\frac{1}{\sqrt{2\pi(37.6006439396)}}=0.0650597552,
\qquad -\frac{47.1402550765}{75.2012878792}=-0.6268543586
```

```math
p(x\mid y=0)=0.0650597552\times e^{-0.6268543586}
=0.0650597552\times0.5342697816
\approx0.0347594612
```

### Class 1

```math
p(x\mid y=1)=\frac{1}{\sqrt{2\pi(38.3874860346)}}
 e^{-\frac{(57.0681539668-56.7986993530)^2}{2(38.3874860346)}}
```

```math
(x-\hat\mu_1)^2=(0.2694546138)^2=0.0726057889
```

```math
\frac{1}{\sqrt{2\pi(38.3874860346)}}=0.0643895263,
\qquad -\frac{0.0726057889}{76.7749720691}=-0.0009456961
```

```math
p(x\mid y=1)=0.0643895263\times e^{-0.0009456961}
=0.0643895263\times0.9990547510
\approx0.0643286622
```

## 4. Prior times likelihoods

G, pages 18-21; mixing Gaussian and categorical likelihoods follows N, page 13.

```math
w_c=P(y=c)\,p(x\mid y=c)\,P(cat=B\mid y=c)
```

Using unrounded intermediate values:

```math
w_0=0.75\times0.03475946117789102\times0.292817679558011
=0.007633638573597612
```

```math
w_1=0.25\times0.06432866216271015\times0.12704918032786885
=0.002043225949840179
```

## 5. Normalisation

G, page 22:

```math
P(y=1\mid x,cat=B)=\frac{w_1}{w_0+w_1}
```

```math
w_0+w_1=0.007633638573597612+0.002043225949840179
=0.00967686452343779
```

```math
P(y=1\mid x,cat=B)
=\frac{0.002043225949840179}{0.00967686452343779}
=0.21114545366336337\approx21.11\%
```

## 6. Function comparison

The same training rows and test observation are used in the two-feature model, with alpha = 1.

| Method | P(y=1 given f1 and cat) |
|---|---:|
| Direct calculation | 0.21114545366336337 |
| Function output | 0.21114545366336357 |

The difference is below 0.000000000000001, consistent with floating-point rounding. The predicted class is 0 because the posterior is below 0.5.
