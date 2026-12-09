# Finite Effects, Training Calibration, and Donor Attribution of Anchor Channels

## Supplementary Note: Unified Mathematical Appendix (v3)

Sections 1–10 trace the finite effect of clamping a designated late-layer channel through masked cross-entropy loss, quantization write-back, mean pooling, and donor-level regression. Sections 11–13 analyze decoder-side training gradients, omitted-depth sensitivity on the canonical 297-donor panel, and mid-FFN activation soft-capping. Section 14 proves the second-moment constant-energy decomposition and the irreducible depth lower bound under exact affine reconstruction of lineage means. Section 15 maps these theoretical conditions onto empirical results across two pretraining scales, eight matched-backbone architectures, ten training milestones, and three-seed full-scale replication. Throughout this Supplementary Note, Theorem 1 denotes the finite-clamping cross-entropy identity; the frozen-Jacobian single-column signal-to-noise ratio used in the main text is stated precisely in Section 13 (Eq. (28)).

We analyze the finite effect of intervening on a late-layer channel in a trained biological foundation model. The three experimental arms in Fig. 2d have distinct operational meanings: zero-clamping removes the entire channel signal, common-mean clamping preserves the panel mean while removing cell-to-cell variation, and native activation retains both components. A scalar activation that is nearly constant across samples can, upon write-back, shift relative probabilities across tens of thousands of vocabulary tokens. Here we propagate this intervention to real masked cross-entropy loss and test a stronger hypothesis: whether a fixed per-gene bias determined solely by gene frequency suffices to reproduce the channel's effect.

### 1. Intervention Target and Identifiable Quantities

Fixing a model checkpoint, input sequence, masking pattern, and target position defines a context $x$. Let $y$ be the ground-truth masked token and $\mathcal{V}$ the complete decoding vocabulary (including special tokens). On `Geneformer-V2-316M`, we intervene on channel `#1785` of the Layer-17 feed-forward down-projection (`FC2`) input at the `[CLS]` position and read full-vocabulary logits at real masked positions. Let $z^0(x)$ and $z^1(x)$ denote the zero-clamped and native model logits, $d_x = z^1 - z^0$, and $p_j = \operatorname{softmax}(z^j)$ for $j \in \{0, 1\}$. Unless subscripted otherwise, expectations are taken over the vocabulary distribution at context $x$. Define the centering operator and local covariance inner product

$$
C_p u = u - \mathbf{1}\mathbb{E}_p u, \qquad
\langle u, v \rangle_p = \operatorname{Cov}_p(u, v), \qquad
\|u\|_p^2 = \operatorname{Var}_p(u). \tag{1}
$$

**Proposition 1 (Identifiability up to a context-dependent constant).** Under finite logits, two vocabulary shift vectors induce the same conditional distribution if and only if they differ by a context-dependent constant vector across the vocabulary. Hence $\|\cdot\|_p$ is a norm on the quotient space modulo constant vectors.

**Proof.** Any log-probability ratio under softmax equals the corresponding logit difference. Equal probabilities force all pairwise logit differences to match; conversely, adding a uniform constant across all vocabulary coordinates scales numerator and denominator identically. Because every softmax probability is strictly positive, zero variance corresponds exclusively to constant vectors. Two notions of constancy must therefore be distinguished: a channel that is constant across *cells* can write a vector that varies across *genes*, whereas a logit shift constant across *genes* leaves every predicted probability unchanged.

**Identifiability boundary.** For a linear write-back $c_x + w a_x$ with $a_x = \mu + u_x$, reparameterizing $c'_x = c_x + w\mu$ and $a'_x = u_x$ preserves every native output identically across all samples, yet setting the channel to zero yields different outputs under the two parameterizations. Consequently, native logits or loss alone cannot uniquely identify a physical neuron; what is identifiable is the causal effect of a specified intervention at a specified layer and position in a fixed checkpoint. Even when $w\mu$ is constant, subsequent attention and nonlinearities can render the final vocabulary shift $d_x$ context-dependent.

### 2. Finite-Clamping Cross-Entropy Identity

**Theorem 1 (Target-token gain and renormalization cost).** Let $\ell_j(x, y) = -\log p_j(y \mid x)$. The exact per-token cross-entropy gain of native activation over zero-clamping, $G = \ell_0 - \ell_1$, decomposes as

$$
G(x, y) = (C_{p_0} d_x)_y - K_x, \qquad
K_x = D_{\mathrm{KL}}(p_0 \Vert p_1) \ge 0. \tag{2}
$$

Define the exponential-family path $p_t(v) \propto p_0(v) e^{t d_x(v)}$ and cumulant generating function $A(t) = \log \sum_v p_0(v) e^{t d_x(v)}$. Then

$$
K_x = \int_0^1 (1 - t) \operatorname{Var}_{p_t}(d_x)\,\mathrm{d}t, \qquad
0 \le K_x \le \tfrac{1}{8}[\max_v d_x(v) - \min_v d_x(v)]^2. \tag{3}
$$

**Proof.** Taking log-probability ratios gives $G = d_x(y) - A(1)$. Direct differentiation yields $A(0) = 0$, $A'(0) = \mathbb{E}_{p_0} d_x$, and $A''(t) = \operatorname{Var}_{p_t}(d_x)$ ([Wainwright & Jordan, 2008](https://doi.org/10.1561/2200000001)). Moreover, $\mathbb{E}_{p_0}\log(p_0 / p_1) = A(1) - A'(0)$. The integral remainder of Taylor's theorem gives Eq. (3), and Popoviciu's inequality bounds the variance of any bounded variable by one quarter of its squared range. Because this interpolation connects the two output endpoints directly, Eq. (2) holds exactly for any finite clamping magnitude and is distinct from a physical half-activation forward pass.

**Corollary 1 (Same-site versus cross-sample low-minus-high contrasts).** Comparing two candidate tokens at the same context gives $G(x, y_L) - G(x, y_H) = d_x(y_L) - d_x(y_H)$. In real masked data, however, low- and high-frequency ground-truth tokens occur at different masked sites, so the renormalization term does not cancel automatically. Let $\mathcal{D}$ denote the linear operator that averages within each frequency stratum per cell, averages across cells carrying that stratum per donor, and takes the unweighted mean of low-minus-high differences across donors with both strata present. By linearity,

$$
T = \mathcal{D} G = \mathcal{D}[(C_{p_0} d_x)_y] - \mathcal{D} K_x. \tag{4}
$$

Even though $K_x \ge 0$ pointwise, $\mathcal{D} K_x$ can be negative when high-frequency targets incur larger renormalization costs. A vocabulary-wide rank correlation between gene frequency and mean logit shift omits the contexts, true labels, and donor weights in Eq. (4) and therefore cannot by itself determine the sign of $T$.

### 3. Frequency-Correction Hypothesis and Falsifiable Predictions

Estimate empirical gene occurrence proportions $\pi_v$ on a reference donor split disjoint from evaluation donors, and define the inverse-log-frequency template $f(v) = -\log \pi_v$. If a channel applied only a fixed inverse-frequency correction, there would exist a shared scalar $\theta$ such that $d_x = \theta f + c_x \mathbf{1}$; $\theta > 0$ raises the log-odds of rare relative to frequent tokens by $\theta \log(\pi_H / \pi_L)$. Unlike logit-adjustment schemes that inject a known class prior during training ([Menon et al., 2021](https://arxiv.org/abs/2007.07314)), here $\theta f$ is a falsifiable model of an emergent internal channel's output.

**Theorem 2 (When masked risk favors the frequency direction).** Let $q_x$ be the true conditional masked-target distribution with baseline $p_0$ frozen, and define the population cross-entropy $R(\theta)$ of $p_\theta(v \mid x) \propto p_0(v \mid x) e^{\theta f(v)}$. For finite $\mathcal{V}$ and bounded $f$,

$$
R'(0) = \mathbb{E}_x[\mathbb{E}_{p_0} f - \mathbb{E}_{q_x} f], \qquad
R''(\theta) = \mathbb{E}_x \operatorname{Var}_{p_\theta}(f). \tag{5}
$$

Whenever $\mathbb{E}_x \mathbb{E}_{q_x} f > \mathbb{E}_x \mathbb{E}_{p_0} f$, sufficiently small $\theta > 0$ strictly reduces risk. If $f$ is non-constant and the true mean lies strictly between $\min f$ and $\max f$, the unique finite minimizer $\theta^*$ satisfies $\mathbb{E}_x \mathbb{E}_{p_{\theta^*}} f = \mathbb{E}_x \mathbb{E}_{q_x} f$, with sign governed by the initial mean gap.

**Proof.** Differentiating the risk increment $\mathbb{E}_x[\log \mathbb{E}_{p_0} e^{\theta f} - \theta \mathbb{E}_{q_x} f]$ yields Eq. (5). Strictly positive variance gives strict convexity. As $\theta \to \pm\infty$, $\mathbb{E}_{p_\theta} f$ approaches $\max f$ and $\min f$; continuity, strict monotonicity, and bounded convergence establish existence and uniqueness. If the baseline is already calibrated to $q_x$, then $\theta^* = 0$. Theorem 2 characterizes when the objective rewards a frequency shift; whether training dynamics concentrate that shift into a single late-layer channel requires separate evidence.

**Theorem 3 (Output-direction projection and risk remainder).** On a donor set with specified donor, cell, and site weights $\mathbb{E}_x$, define the probability-weighted squared error $L(\theta) = \mathbb{E}_x \operatorname{Var}_{p_0}(d_x - \theta f)$. Whenever the denominator is positive, the unique minimizer satisfies

$$
\hat{\theta} = \frac{\mathbb{E}_x \operatorname{Cov}_{p_0}(d_x, f)}{\mathbb{E}_x \operatorname{Var}_{p_0}(f)}, \qquad
L(\theta) - L(\hat{\theta}) = (\theta - \hat{\theta})^2 \mathbb{E}_x \operatorname{Var}_{p_0}(f). \tag{6}
$$

For any candidate shift $s_x$ (including a fixed per-gene vector), let $p_s \propto p_0 e^{s_x}$, $r_x = d_x - s_x$, $G_s = \log(p_s(y)/p_0(y))$, and $D_x = \max r_x - \min r_x$. Then

$$
G - G_s = (C_{p_s} r_x)_y - D_{\mathrm{KL}}(p_s \Vert p_1), \tag{7}
$$

$$
|\mathbb{E}_{q_x}(G - G_s)| \le
\sqrt{\chi^2(q_x \Vert p_s) \operatorname{Var}_{p_s}(r_x)}
+ \tfrac{1}{2} e^{D_x} \operatorname{Var}_{p_s}(r_x), \tag{8}
$$

where $\chi^2(q \Vert p) = \sum_v (q_v - p_v)^2 / p_v$.

**Proof.** Completing the square gives Eq. (6). Applying Eq. (2) from baseline $p_s$ with residual shift $r_x$ gives Eq. (7). The conditional target expectation equals $\mathbb{E}_{p_s}[(q_x/p_s - 1) C_{p_s} r_x]$, bounded by Cauchy–Schwarz. Along the residual path, $p_{s+tr} / p_s \le e^{D_x}$, so $\operatorname{Var}_{p_{s+tr}}(r_x) \le e^{D_x} \operatorname{Var}_{p_s}(r_x)$; substituting into Eq. (3) yields Eq. (8). Because Eq. (8) can be loose for very rare targets, both probability-weighted vocabulary variance explained and realized masked-target loss must be reported jointly.

**Corollary 2 (Free per-gene constant bias).** Letting $H_x = \operatorname{diag}(p_0) - p_0 p_0^\top$ so that $u^\top H_x u = \operatorname{Var}_{p_0}(u)$, minimizing the training-fold weighted variance over an unconstrained fixed vector $b \in \mathbb{R}^{|\mathcal{V}|}$ solves

$$
H b = h, \qquad H = \mathbb{E}_x H_x, \qquad h = \mathbb{E}_x H_x d_x. \tag{6a}
$$

**Proof.** Expanding $\mathbb{E} d_x^\top H_x d_x - 2 b^\top h + b^\top H b$ shows that because every softmax entry is strictly positive, $\ker(H) = \operatorname{span}(\mathbf{1})$ and $h \perp \mathbf{1}$, giving a unique solution modulo constants. With $D = \operatorname{diag}(\mathbb{E}_x p_0)$ and $v = \sqrt{\mathbb{E}_x p_0}$, under the gauge $v^\top D^{1/2} b = 0$ the preconditioned operator $D^{-1/2} H D^{-1/2} + v v^\top$ is strictly positive definite and admits matrix-free conjugate-gradient solves without forming a $|\mathcal{V}| \times |\mathcal{V}|$ Hessian. Because training-fold optimality does not guarantee out-of-fold generalization, estimation and scoring are performed on disjoint donor folds.

**Two diagnostic counterexamples.** A uniform shift across all vocabulary tokens produces arbitrarily large raw logit norms with identically zero effect in Eq. (2). Conversely, in a binary baseline $p_0 = (1 - \varepsilon, \varepsilon)$ with shift $d = (0, 1)$, as $\varepsilon \to 0$ the probability-weighted variance $\operatorname{Var}_{p_0}(d) \to 0$ while the true-target gain for class 2 satisfies $G(x, 2) \to 1$ nat. Probability-weighted shift energy and realized gain on rare ground-truth labels are therefore fundamentally distinct estimands.

### 4. Scope of Mean Clamping and Physical Intervention Paths

Let $a_x$ be the native channel activation, $\mu$ the shared scalar clamp value, and $F_x(s)$ the downstream loss when the channel is set to $s$ with all other upstream activations fixed. Three observable endpoints satisfy

$$
F_x(0) - F_x(a_x) = [F_x(0) - F_x(\mu)] + [F_x(\mu) - F_x(a_x)]. \tag{9}
$$

If $F_x$ is differentiable on $[\mu, a_x]$ with $|F_x'| \le L_x$, the residual is bounded by $L_x |a_x - \mu|$, and its population mean absolute value by $\sqrt{\mathbb{E} L_x^2\,\mathbb{E}(a_x - \mu)^2}$. Low CV bounds activation dispersion alone, not readout sensitivity. Defining $T_0 = \mathcal{D}[F_x(0) - F_x(a_x)]$ and $T_\mu = \mathcal{D}[F_x(\mu) - F_x(a_x)]$, the common-mean recovered fraction is $1 - T_\mu / T_0$ (for $T_0 \neq 0$), estimated as a ratio whose numerator and denominator are resampled jointly in donor bootstrap replicates; this ratio may exceed 1 and need not sum to 1 across interacting channels.

**Lemma 1 (Half-amplitude test of local linearity).** Let $z_x(t)$ denote the real-arithmetic forward-pass logits with the channel set to $t a_x$. Whenever $z_x''$ exists, under any fixed norm or seminorm,

$$
\left\|z_x(1/2) - \tfrac{1}{2}(z_x(1) + z_x(0))\right\|
\le \tfrac{1}{8} \sup_{0 \le t \le 1} \|z_x''(t)\|. \tag{10}
$$

**Proof.** Expanding $z_x(0)$ and $z_x(1)$ to first order around $t = 1/2$ and averaging cancels the first derivative and leaves integral remainder weights summing to $1/8$. In low-precision arithmetic, observed midpoint deviation reflects both network nonlinearity and numerical rounding, whereas Eq. (2) remains exact at the endpoints under both.

**Two-channel interaction.** For two continuously gated channels $(u, v) \in [0, 1]^2$ with $C^2$ logit field $z(u, v)$ and $F = -\log p_y$, the exact departure from additivity is

$$
F(1, 1) - F(1, 0) - F(0, 1) + F(0, 0)
= \int_0^1 \!\int_0^1 \left\{ \operatorname{Cov}_p(\partial_u z, \partial_v z) + \mathbb{E}_p[\partial_{uv} z] - (\partial_{uv} z)_y \right\} \mathrm{d}u\,\mathrm{d}v. \tag{11}
$$

**Proof.** Differentiating $\partial_u F = \mathbb{E}_p \partial_u z - (\partial_u z)_y$ with respect to $v$ generates the softmax covariance term; applying the fundamental theorem of calculus twice gives Eq. (11). Thus softmax renormalization induces non-zero loss interactions even if logit-level effects add linearly.

### 5. From Channel Means to Quantization Boundary Drift

For a linear write-back $c_i = W a_i$ with weight quantization error $E$ and activation quantization error $e_i$, the exact write-back perturbation in fixed coordinates is

$$
\delta c_i = E a_i + W e_i + E e_i. \tag{12}
$$

Let $g_i(c)$ be a possibly context-dependent scalar downstream boundary margin with gradient $q_i = \nabla g_i(c_i)$ and Hessian operator norm along the segment bounded by $H_i$. Setting $\gamma_{ik} = q_i^\top E_{:k}$ and $\alpha_{ik} = q_i^\top W_{:k}$, taking expectations over any sample distribution with finite second moments gives

$$
\begin{aligned}
\mathbb{E}\Delta g &= \sum_k \Big[\bar{\gamma}_k \mu_k + \operatorname{Cov}(\gamma_{ik}, a_{ik}) + \bar{\alpha}_k \mathbb{E} e_{ik} + \operatorname{Cov}(\alpha_{ik}, e_{ik}) + \mathbb{E}(\gamma_{ik} e_{ik})\Big] + \mathbb{E} R_i, \\
|R_i| &\le \tfrac{1}{2} H_i \|\delta c_i\|^2.
\end{aligned} \tag{13}
$$

**Proof.** Projecting Eq. (12) onto $q_i$, summing over channels, applying $\mathbb{E}[XY] = \mathbb{E} X\,\mathbb{E} Y + \operatorname{Cov}(X, Y)$, and bounding the Taylor remainder yields Eq. (13).

**Sign-prediction condition.** For a channel subset $S$, let $M = \sum_{k \in S} \bar{\gamma}_k \mu_k$. If the sum of absolute upper bounds on all remaining terms in Eq. (13) is strictly smaller than $|M|$, then $\operatorname{sign}(\mathbb{E}\Delta g) = \operatorname{sign}(M)$. The exact single-column identity $|\mathbb{E}(\gamma a)|/\operatorname{sd}(\gamma a) = |\mu_a|/\sigma_a$ holds only for fixed nonzero $\gamma$ and $\sigma_a > 0$; cell-varying projections can cancel or dilute the static signal.

### 6. Correlated-Noise Bounds under Mean Pooling

Let $d_{it}$ be the quantized-minus-reference representation perturbation of cell $i$ at non-`[CLS]` token position $t$, with $m_t = \mathbb{E}_i d_{it}$, $u_{it} = d_{it} - m_t$, prefix mean $\bar{d}_{i,T} = T^{-1}\sum_{t=1}^T d_{it}$, shared mean $b_T = T^{-1}\sum_{t=1}^T m_t$, and cross-position covariance $K_{st} = \mathbb{E}_i \langle u_{is}, u_{it} \rangle$. Define residual variance $V_T = \mathbb{E}_i \|\bar{d}_{i,T} - b_T\|^2$ and coherent share $C_T = \|b_T\| / \mathbb{E}_i \|\bar{d}_{i,T}\|$ (for positive denominator).

**Theorem 4 (Exact pooling variance and coherence bounds under positional heterogeneity and correlation).**

$$
V_T = T^{-2} \sum_{s,t \le T} K_{st}, \qquad
\frac{\|b_T\|}{\sqrt{\|b_T\|^2 + V_T}} \le C_T \le 1. \tag{14}
$$

If positions are equivariant ($K_{tt} = \sigma^2 > 0$) and equicorrelated ($K_{st} = \rho \sigma^2$ for $s \neq t$, requiring $-1/(T-1) \le \rho \le 1$), then

$$
V_T = \sigma^2 \left\{\rho + \frac{1 - \rho}{T}\right\}. \tag{15}
$$

**Proof.** Expanding the squared norm of the centered average gives $V_T$. Jensen's inequality yields $\|b_T\| \le \mathbb{E}\|\bar{d}_{i,T}\| \le \sqrt{\mathbb{E}\|\bar{d}_{i,T}\|^2} = \sqrt{\|b_T\|^2 + V_T}$, establishing Eq. (14). Counting $T$ diagonal and $T(T-1)$ off-diagonal entries yields Eq. (15). Only when $\rho = 0$ does RMS decay as $1/\sqrt{T}$; empirical $m_t$ and positional variances can vary with $T$, so declining $V_T$ alone does not force $C_T$ to be strictly monotone for all $T$.

**Empirical check.** Across 1,024 long lung-cell sequences from the same `M2` checkpoint over eight prefix lengths (`T = 1 → 511`), centered error RMS falls by `3.76×` (rotation off) and `4.00×` (rotation on), compared with $\sqrt{511} = 22.61\times$ under i.i.d. noise. Observed $\|b_T\|$ spans `0.499–0.764` and `0.510–0.794`, and all 16 settings satisfy Eq. (14).

### 7. Why Near-Constant Channels Still Confound Disease Attribution

Consider a donor-level activation $A = \mu + \epsilon D$ with $\epsilon > 0$ and non-degenerate bounded depth $D$. Letting $\epsilon \downarrow 0$ with fixed $\mu \neq 0$ drives $\mathrm{CV}(A) \to 0$ while keeping $\operatorname{Corr}(A, D) = 1$ identically: low CV never precludes strong depth coupling.

On a fixed donor cohort and linear scale, let $Y$ be channel activation, $H$ the disease indicator, $D$ sequencing depth, and $Z$ the matrix of study fixed effects and other covariates (including intercept). Residualizing $Y, H, D$ against $Z$ (denoted by tildes) with full column rank $[\tilde{H}, \tilde{D}]$, the omitted-depth shift in the disease coefficient obeys the exact finite-sample identity

$$
\hat{\beta}_H^{(-D)} - \hat{\beta}_H = \hat{\beta}_D \frac{\langle \tilde{H}, \tilde{D} \rangle}{\|\tilde{H}\|^2}. \tag{16}
$$

**Proof.** Taking the inner product of the residualized full regression with $\tilde{H}$ eliminates the full-model residual and divides by $\|\tilde{H}\|^2$. Eq. (16) holds strictly when comparing nested models on the identical donor panel, scaling, and covariate design.

### 8. Donor Panel and Cross-Fitting Estimation Protocol

We evaluate frozen `Geneformer-V2-316M` weights on the archived HLCA cache. Sorting all 449 eligible donors alphabetically by `donor_id`, the first 224 donors serve solely to construct the frequency template, and 512 lung cells (`len ≥ 64`, 207 unique donors, 38,001 real 15%-masked positions; 206 paired donors with both high- and low-frequency strata present) are drawn from the remaining 225 donors (panel seed 2026, mask seed 2027). Frequency strata use the 50th and 90th percentiles of target-gene frequencies from the original evaluation panel.

For each valid gene $v$, we tally cell counts $n_v$ within the first 512 tokens across the 224 reference donors and set $f(v) = -\log[(n_v + 1)/(N + 1)]$. The 207 evaluation donors are split by parity of sorted index into two folds. On each training fold we fit: (i) the single-coefficient inverse-log-frequency model (Eq. (6)); (ii) an unweighted arithmetic-mean per-gene template; and (iii) the Fisher-weighted optimal free per-gene bias solving Eq. (6a) via preconditioned conjugate gradients. Each fitted template $s_x$ is added back to the held-out zero-clamped logits to recompute full softmax probabilities and two endpoints: realized contrast $T_s = \mathcal{D} G_s$ and held-out probability-weighted variance explained

$$
Q_s = 1 - \frac{\mathbb{E}_x \operatorname{Var}_{p_0}(d_x - s_x)}{\mathbb{E}_x \operatorname{Var}_{p_0}(d_x)}. \tag{17}
$$

Uncertainty is quantified via 20,000 paired donor percentile bootstrap resamples (seed 20261208). Primary runs use BF16; paired precision controls use identical weights and inputs in FP32 with TF32 disabled.

### 9. Empirical Validation of Sections 1–8

![Supplementary Fig. A1. Realized masked-loss decomposition, out-of-fold template variance explained, and half-amplitude precision sensitivity.](anchor_validation.pdf)

**Realized finite clamping effect.** In BF16 across the 206 paired donors, zeroing `L17 #1785` yields a low-minus-high loss contrast of **0.005116 nats** (95% CI `0.002595–0.007920`), decomposing via Eq. (4) into $0.004856 - (-0.000260) = 0.005116$ (centered target shift 95% CI `0.002351–0.007631`; KL contrast `−0.000430` to `−0.000124`). Across all 38,001 masked targets, Eq. (2) holds to a maximum absolute residual of $3.48 \times 10^{-15}$ nats, matching the archived donor table to within $1.12 \times 10^{-6}$ nats.

**Relation to 88.5% recovery.** Native-minus-zero contrast (`0.005116 nats`) and mean-clamp residual (`0.000591 nats`) yield a common-mean recovery of **88.46%** via Eq. (9) (archived 50,000-resample paired donor bootstrap 95% CI `71.0%–110.5%`). The main-text value **0.005125 nats** is the separate target-minus-top-5-controls contrast and should not be conflated with Eq. (4).

**Fixed frequency versus free per-gene templates.** In out-of-fold BF16 scoring (fold slopes `0.000993`, `0.001178`), the single inverse-log-frequency coefficient achieves $Q = \mathbf{0.118\%}$ (95% CI `0.063%–0.168%`) while predicting $T_s = 0.002065$ nats (**40.4%** of observed $T$). The unweighted arithmetic-mean template yields $Q = 0.020\%$ ($T_s = 0.001515$ nats), whereas solving Eq. (6a) raises $Q$ to **10.17%** ($T_s = 0.005893$ nats). In paired FP32 arithmetic, $T = \mathbf{0.004299}$ nats (95% CI `0.002341–0.006667`), the single-frequency template reaches $Q = \mathbf{0.347\%}$ ($T_s = 0.002116$ nats, **49.2%** of $T$), and the Eq. (6a) template reaches $Q = \mathbf{37.21\%}$ ($T_s = 0.005783$ nats).

**Midpoint precision sensitivity and cross-modal comparison.** Relative half-amplitude midpoint deviation (Lemma 1) is **59.64%** in BF16 (Fisher RMS `0.03424` logits) but drops to **6.17%** in FP32 (`0.02050` logits), demonstrating strong precision sensitivity. In `ESM-2-650M`, regressing the 20-amino-acid `[CLS]` mean shift against inverse log Swiss-Prot frequency gives slope `0.1513`, $R^2 = 42.59\%$, and leave-one-AA-out MSE reduction `33.95%`; because this is an unweighted `[CLS]` summary across 20 amino acids rather than a $p_0$-weighted masked-site $Q_s$ (Eq. (17)), the percentages are not directly comparable across modalities.

### 10. Scope of Claims Supported by Sections 1–9

Two empirically closed facts follow from Sections 1–9: first, a nearly constant scalar activation at `[CLS]` alters vocabulary competition at real masked positions, closing the donor-level low-minus-high gain exactly per site and per donor; second, a transferable per-gene baseline template fitted under the prediction-weighted criterion carries this contrast across held-out donor folds, with a prominent frequency gradient alongside gene-specific corrections. Disease-coefficient sensitivity, independent biological signals, and pretraining dynamics are addressed next in Sections 11–15.


### 11. From Masked Risk to Prior Gradients and Late-Layer Write-Back

Taking valid masked positions $c$ as sampling units with target distribution $q_c$, depth input $z_c$, feature vector $F_c = (1, \psi(z_c)^\top)^\top$ where $\psi = \phi(z_c) - \phi(0)$ enforces the reference-depth constraint $\psi(0) = 0$, stack $b^\top$ and $W_{\rm depth}$ into $\Theta$. With backbone and $\phi$ fixed, logits are $a_c + \Theta^\top F_c$, where $a_c = W_{\rm head}\mathrm{LN}_f(x_{L,c})$. Assume finite vocabulary, finite parameters, and $\mathbb{E}\|F_c\|^2 < \infty$.

**Theorem 5 (Calibration of vocabulary intercept and chosen depth moments).** Let $e_c = p_c - q_c$. The gradient of masked cross-entropy $\mathcal{R}$ with respect to $\Theta$ and its directional curvature along any matrix $A$ are

$$
M = \nabla_\Theta \mathcal{R} = \mathbb{E}[F_c e_c^\top]
= \begin{pmatrix} \bar{g}^\top \\ G_\psi \end{pmatrix}, \qquad
D^2\mathcal{R}[A, A] = \mathbb{E}_c\,\mathrm{Var}_{p_c}((A^\top F_c)_v). \tag{18}
$$

In `V0`, $M$ is the derivative with respect to introducing a bypass at the current model; $M \neq 0$ if and only if at least one tested moment has a residual, with first-order risk drop $-\|M\|_F^2$ along $-M$. Any finite unpenalized stationary point of `V1` satisfies marginal calibration $\mathbb{E} p_c(v) = \mathbb{E} q_c(v)$ for every gene $v$; any finite unpenalized joint stationary point of `V2` additionally satisfies $G_\psi = 0$.

**Proof.** Differentiating $\log \sum_v \exp(a_v + (\Theta^\top F)_v) - q^\top(a + \Theta^\top F)$ along $A$ gives $\langle A, F e^\top \rangle_F$ at first order and $\mathrm{Var}_{p_c}((A^\top F_c)_v)$ at second order. Every row of $M$ is orthogonal to $\mathbf{1}$, so stationary points under a zero-sum gauge satisfy $M = 0$. Finite stationarity is conditional: unseen classes can drive unpenalized intercepts toward $-\infty$, and zero moment residual does not preclude conditional errors whose projection onto $F$ vanishes (e.g., three equally weighted depths $-1, 0, 1$ with residuals proportional to $(1, -2, 1)(t, -t)$ have $\bar{g} = G_z = 0$ despite non-zero error at every depth).

**Stationarity under decoupled weight decay (`AdamW`).** Under explicit quadratic penalty $\mathcal{R} + \lambda \|\Theta\|_F^2 / 2$, exact stationarity yields $M = -\lambda \Theta$. In our experiments using `AdamW(weight_decay=0.01)` with global gradient-norm clipping at 1, let $\widehat{m}_t, \widehat{v}_t$ be bias-corrected moments of the clipped gradient and $S_t = \operatorname{diag}(\sqrt{\widehat{v}_t} + \epsilon)$. For positive step size $\eta_t$,

$$
\frac{\theta_t - \theta_{t+1}}{\eta_t} = S_t^{-1}\widehat{m}_t + \lambda \theta_t. \tag{19}
$$

At a true fixed point under constant full-batch gradient and constant clipping factor $0 < \kappa \le 1$, $\widehat{m} = \kappa M$ and $\widehat{v} = (\kappa M)^{\odot 2}$, solving coordinate-wise to

$$
\kappa M_j + \lambda (|\kappa M_j| + \epsilon)\theta_j = 0, \qquad
M_j = -\frac{\lambda \epsilon\,\theta_j}{\kappa(1 - \lambda |\theta_j|)}. \tag{20}
$$

Whenever $\lambda \|\theta\|_\infty \le a < 1$ and $\kappa \ge \kappa_0 > 0$, $\|M\|_F \le \lambda \epsilon \|\theta\|_F / [\kappa_0(1 - a)]$.

**Late-layer write-back and local bilinear saddle point.** Letting $P = I - \mathbf{1}\mathbf{1}^\top / d$, $v = P x$, $\sigma^2 = \|v\|^2 / d + \epsilon_{\rm LN}$, $\hat{x} = v / \sigma$, and affine gain $s$, the LayerNorm Jacobian is

$$
J_f(x) = \frac{\operatorname{diag}(s)}{\sigma}\left(P - \frac{\hat{x}\hat{x}^\top}{d}\right), \qquad
J_f(x) v = \operatorname{diag}(s) v\,\epsilon_{\rm LN} / \sigma^3. \tag{21}
$$

Writing $B_{c,\ell t}$ for the Jacobian from layer-position $(\ell, t)$ to masked site $c$ and $b_{\ell t} = \mathbb{E}[B_{c,\ell t}^\top J_f^\top W_{\rm head}^\top e_c]$, a small write-back $w_k \mu_k$ produces mean first-order risk change $\mu_k b_{\ell t}^\top w_k$. Treating scalar $a$ and vector $w$ as free parameters entering only via $a w$, the origin has zero gradient and, whenever $b_{\ell t} \neq 0$, a bilinear saddle with eigenvalues $\pm \|b_{\ell t}\|$ (changing to $\lambda - \|b_{\ell t}\|$ under Euclidean weight decay $\lambda$). Because GELU acts coordinate-wise and `AdamW` is not rotation-equivariant, initialization and preconditioning break coordinate symmetry without guaranteeing a unique layer order.

**Initialization plateau diagnosis.** Under tied embeddings with zero-mean, covariance $\sigma_{\rm emb}^2 I$ decoding rows $w_v$, $\mathrm{Var}(w_v^\top \tilde{x} \mid \tilde{x}) \approx d \sigma_{\rm emb}^2$, giving initial logit s.d. `16.0` for $\sigma_{\rm emb} = 1$ (`nn.Embedding` default) versus `0.32` for GPT-2 `std = 0.02` at $d = 256$; moreover, tied `<mask>` rows produce a self-aligned spike $O(d \sigma_{\rm emb})$. In paired FP32 pre-training forward checks, default initialization gives s.d. `16.080` and CE `177.085 nats` (mask-row top-1 rate `1.0`), whereas scaling tied embeddings by `0.02` immediately reduces s.d. to `0.3203` and CE to `10.0152 nats` (mask-row top-1 rate `0/29`).

### 12. Subspace Omitted-Depth Bias When Disease and Depth Are Non-Orthogonal

Fix $n$ donors, binary disease indicator $H$, depth vector $D$, and study/intercept design matrix $W$ with residualizer $M_W = I - W W^+$. Set $X = M_W Z$, $h = M_W H$, $d = M_W D$ (assuming $h, d$ linearly independent), $S = \operatorname{col}(X)$, and $P_S = X X^+$. Normalize linear readouts $y = X u$ to unit within-study residual RMS ($\|y\|_2 = \sqrt{n}$) while keeping $H$ in 0/1 units.

**Theorem 6 (Exact worst-case omitted-depth bias across linear readouts).** Let $a = h^\top d / \|h\|^2$ and $r = d - a h$. For every readout $y = X u$,

$$
\Delta_H(y) = a \frac{r^\top y}{\|r\|^2}, \qquad
B_S = \sup_{\|Xu\| = \sqrt{n}} |\Delta_H(X u)|
= \frac{\sqrt{n}\,|a|}{\|r\|^2} \|P_S r\|. \tag{22}
$$

**Proof.** Substituting the within-study depth slope $r^\top y / \|r\|^2$ into Eq. (16) and applying Cauchy–Schwarz to $(P_S r)^\top y$ gives Eq. (22), attained at $y_\pm = \pm \sqrt{n}\,P_S r / \|P_S r\|$ whenever $P_S r \neq 0$. Expanding in $H_* = h / \|h\|$, $D_* = d / \|d\|$, and $c = H_*^\top D_*$ yields

$$
B_S^2 = \frac{n c^2}{\|h\|^2 (1 - c^2)^2}
\left[D_*^\top P_S D_* - 2 c\,H_*^\top P_S D_* + c^2 H_*^\top P_S H_*\right]. \tag{23}
$$

**Ridge control and kernel leverage.** Let $X_s = M_W Z_s$ standardize each study-residualized column by its population s.d. plus $10^{-5}$, and set $K = X_s X_s^\top / p$. For unit vector $v$ and $\alpha > 0$, define $J_\alpha(v) = v^\top K(K + \alpha I)^{-1} v$. With positive eigenvalues $\nu_i$ and eigenvectors $u_i$ of $K$,

$$
J_\alpha(v) = \sum_i \frac{\nu_i}{\nu_i + \alpha} (u_i^\top v)^2
= \sup_{w \neq 0} \frac{(v^\top X_s w)^2}{\|X_s w\|^2 + p \alpha \|w\|^2}, \qquad
J_\alpha(v) \le R_S^2(v) \le (1 + \alpha / \nu_{\min}^+) J_\alpha(v). \tag{24}
$$

**Corollary (Orthogonal spreading).** Taking orthonormal $H_*, e, z_1, \dots, z_p$ with $0 < R^2 < 1 - c^2$ and

$$
D_* = c H_* + \sqrt{R^2 / p} \sum_{j=1}^p z_j + \sqrt{1 - c^2 - R^2}\,e, \tag{25}
$$

every single coordinate has squared correlation $R^2 / p$ (vanishing as $p \to \infty$), yet the subspace bound remains $B_S = (\sqrt{n}/\|h\|)\,|c|\sqrt{R^2}/(1 - c^2)$ independent of $p$; under unit-RMS disease coding ($\|h\| = \sqrt{n}$), this simplifies to $B_S = |c|\sqrt{R^2}/(1 - c^2)$ (e.g., for $p = 256, c = 0.4, R^2 = 0.45$, mean per-coordinate $r^2 = 0.00176$ while $B_S = 0.3194$), while empirical donor tables retain 0/1 disease units.

**Corollary 6.1 (Exact supremum on the regularized readout ellipsoid).** With $u = r / \|r\|_2$, $A = X_s^\top X_s + p \alpha I$, and ellipsoid $\mathcal{E}_\alpha = \{y = X_s w : \|X_s w\|^2 + p \alpha \|w\|^2 \le n\}$,

$$
B_{\mathrm{Ridge},\alpha} = \sup_{y \in \mathcal{E}_\alpha} |\Delta_H(y)|
= \underbrace{\frac{\sqrt{n}\,|a|}{\|r\|}}_{B_{\max}} \sqrt{J_\alpha(u)}, \qquad
J_\alpha(u) = u^\top K(K + \alpha I)^{-1} u, \tag{24a}
$$

attained whenever $J_\alpha(u) > 0$ at

$$
w_\pm = \pm \sqrt{\frac{n}{J_\alpha(u)}}\,A^{-1} X_s^\top u
= \pm \sqrt{\frac{n}{J_\alpha(u)}}\,\frac{X_s^\top (K + \alpha I)^{-1} u}{p}. \tag{24b}
$$

**Corollary 6.2 (High-dimensional interpolation ceiling).** Whenever $\operatorname{col}(X_s) = \operatorname{col}(M_W)$ (generic when $p \ge n - \operatorname{rank}(W)$), $P_S r = r$ and Eq. (22) saturates at the purely design-determined ceiling

$$
B_{\max} = \frac{\sqrt{n}\,|c|}{\|h\|\sqrt{1 - c^2}}. \tag{24c}
$$

**Canonical 297-donor audit (25 studies, 272 residual df, 52 strict IPF vs. 245 normal controls, 23,596 cells; $B_{\max} = 0.576746$, $\alpha = 0.1$).**

| Model | Readout | Cols/Rank | Max single col | OLS bound $B_S$ | Ridge bound $B_{\mathrm{Ridge},0.1}$ | $J_d$ | $J_r$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Geneformer` 4-ch | Combined | 4/4 | 0.2919 | 0.3424 | 0.3422 | 0.3786 | 0.3520 |
| `scGPT-53M` | 2-peak | 2/2 | 0.2595 | 0.2815 | 0.2814 | 0.2618 | 0.2381 |
| `scGPT-53M` | CLS 512 | 512/272 | 0.4732 | 0.5767 | 0.5654 | 0.9726 | 0.9610 |
| Round-1 `V0` | CLS | 256/256 | 0.1351 | 0.5712 | 0.2859 | 0.2683 | 0.2457 |
| Round-1 `V0` | MeanPool | 256/256 | 0.0728 | 0.5725 | 0.2848 | 0.2518 | 0.2438 |
| Round-1 `V1` | CLS | 256/256 | 0.3251 | 0.5695 | 0.4534 | 0.6244 | 0.6179 |
| Round-1 `V1` | MeanPool | 256/256 | 0.1357 | 0.5729 | 0.3778 | 0.4276 | 0.4291 |
| Round-1 `V2` | CLS | 256/256 | 0.2914 | 0.5710 | 0.4663 | 0.6580 | 0.6538 |
| Round-1 `V2` | MeanPool | 256/256 | 0.2240 | 0.5749 | 0.4255 | 0.5548 | 0.5444 |
| Round-1 `V3` | CLS | 256/256 | 0.1453 | 0.5683 | 0.2704 | 0.2244 | 0.2199 |
| Round-1 `V3` | MeanPool | 256/256 | 0.1292 | 0.5708 | 0.3120 | 0.2908 | 0.2926 |
| Round-1 `V4` | CLS | 256/256 | 0.2302 | 0.5665 | 0.3667 | 0.4068 | 0.4043 |
| Round-1 `V4` | MeanPool | 256/256 | 0.2918 | 0.5746 | 0.2916 | 0.2435 | 0.2556 |
| Round-1 `V5` | CLS | 256/256 | 0.3448 | 0.5700 | 0.4097 | 0.4995 | 0.5046 |
| Round-1 `V5` | MeanPool | 256/256 | 0.3812 | 0.5733 | 0.4014 | 0.4826 | 0.4844 |
| Round-2 `V0` | CLS | 256/256 | 0.5023 | 0.5762 | 0.5654 | 0.9717 | 0.9612 |
| Round-2 `V0` | MeanPool | 256/256 | 0.4945 | 0.5765 | 0.5649 | 0.9721 | 0.9594 |
| Round-2 `V1` | CLS | 256/256 | 0.4597 | 0.5762 | 0.5608 | 0.9608 | 0.9455 |
| Round-2 `V1` | MeanPool | 256/256 | 0.4305 | 0.5764 | 0.5639 | 0.9701 | 0.9558 |
| Round-2 `V2` | CLS | 256/256 | 0.4570 | 0.5763 | 0.5640 | 0.9646 | 0.9563 |
| Round-2 `V2` | MeanPool | 256/256 | 0.4179 | 0.5766 | 0.5623 | 0.9639 | 0.9504 |
| Round-2 `V3` | CLS | 256/256 | 0.4543 | 0.5763 | 0.5644 | 0.9669 | 0.9576 |
| Round-2 `V3` | MeanPool | 256/256 | 0.4928 | 0.5765 | 0.5632 | 0.9680 | 0.9537 |
| Round-2 `V4` | CLS | 256/256 | 0.4158 | 0.5765 | 0.5649 | 0.9698 | 0.9594 |
| Round-2 `V4` | MeanPool | 256/256 | 0.4866 | 0.5762 | 0.5624 | 0.9634 | 0.9510 |
| Round-2 `V5` | CLS | 256/256 | 0.1783 | 0.5756 | 0.1920 | 0.1105 | 0.1108 |
| Round-2 `V5` | MeanPool | 256/256 | 0.1785 | 0.5757 | 0.1968 | 0.1157 | 0.1164 |
| Round-2 `V6` | CLS | 256/256 | 0.4480 | 0.5765 | 0.5609 | 0.9641 | 0.9458 |
| Round-2 `V6` | MeanPool | 256/256 | 0.4535 | 0.5765 | 0.5602 | 0.9647 | 0.9436 |
| Round-2 `V7` | CLS | 256/256 | 0.0741 | 0.5759 | 0.0992 | 0.0263 | 0.0296 |
| Round-2 `V7` | MeanPool | 256/256 | 0.0740 | 0.5759 | 0.0861 | 0.0181 | 0.0223 |

Across all three independent 501,024-cell seeds (`s05/s06/s07`) and three orders of magnitude of regularization ($\alpha \in \{0.01, 0.1, 1.0, 10.0\}$), `V7` consistently cuts $B_{\mathrm{Ridge},\alpha}$ by **3.2–7.5×** relative to `V4` (`[CLS]` means: `V4` `0.570/0.562/0.540/0.458` vs. `V7` `0.180/0.093/0.074/0.070`; `MeanPool` means: `V4` `0.571/0.563/0.537/0.440` vs. `V7` `0.161/0.086/0.072/0.069`).

### 13. Mid-FFN Soft-Capping, Block Scales, and Directional Drift

**Theorem 7 (Per-block absolute scale bound under mid-FFN soft-capping).** For FFN width $p$, $\epsilon_R > 0$, $\tau > 0$, $u = h / \sqrt{\|h\|^2 / p + \epsilon_R}$, and $a = \tau \tanh(u / \tau)$ entering `FC2`, every coordinate and every unrotated 16-element NVFP4 block $b$ satisfies

$$
|a_k| \le \tau \tanh(\sqrt{p}/\tau) < \tau, \qquad
A_b = \max_{k \in b} |a_k| < \tau, \qquad
s_b^* = A_b / 6 < \tau / 6. \tag{26}
$$

**Proof.** Since $h_k^2 \le \sum_j h_j^2$, $|u_k| \le \sqrt{p}$ and $\tanh$ is strictly bounded by 1. The symmetric E2M1 codebook $\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$ has maximum 6 and maximum adjacent gap $2 s_b^*$, bounding nearest-rounding error by $s_b^*$. Under 16-element orthogonal Hadamard rotation, $\|R a_b\|_\infty \le 4 \|a_b\|_\infty$, giving rotated scale bound $4\tau/6$. In two-level FP8 E4M3 storage (`NVIDIA NVFP4`), the stored block scale $s$ is bounded by $\max(10^{-8}, 72 P / 448)$ for tensor peak $P$.

**Drift corollary and single-column SNR scope.** With learned scalar output gain $g$, the fixed-column static drift obeys

$$
|g \bar{\gamma}_k \mu_k| \le |g|\,|\bar{\gamma}_k| \tau, \qquad
\|\mathbb{E}[g E_{:k} a_{ik}]\|_2 \le |g|\,\|E_{:k}\|_2 \tau. \tag{27}
$$

Because coherent share $C = \|\mathbb{E}\delta\| / \mathbb{E}\|\delta\|$ is scale-invariant (scaling all errors by `0.1` leaves $C$ unchanged), soft-capping bounds *absolute* block-scale error rather than forcing $C$ to shrink monotonically. The main-text frozen-Jacobian single-column signal-to-noise identity holds precisely as

$$
\frac{|\mathbb{E}[\gamma a]|}{\operatorname{sd}(\gamma a)}
= \frac{|\mu|}{\sigma_a} = \frac{1}{\mathrm{CV}}
\qquad (\gamma \neq 0\ \text{fixed},\ \sigma_a > 0,\ \mu \neq 0). \tag{28}
$$

Evaluating total boundary drift requires additionally checking projected activation errors, weight–activation cross terms, remaining columns, and nonlinear remainders (Eq. (13)).

### 14. Theorem 8: Constant-Offset Collapse, View Consistency, and Lineage-Depth Lower Bound

**(i) Second-moment energy decomposition and LayerNorm constraint.** For rows $z_i \in \mathbb{R}^p$ with mean $\bar{z}$ and per-coordinate variance $\sigma_j^2$,

$$
E_Z := n^{-1} \sum_i \|z_i\|^2 = \|\bar{z}\|^2 + \sum_j \sigma_j^2, \qquad
\kappa_{\mathrm{const}} = \frac{\|\bar{z}\|^2}{E_Z} = 1 - \frac{\sum_j \sigma_j^2}{E_Z}, \tag{29}
$$

and for every coordinate with $\bar{z}_k \neq 0$ and $\mathrm{CV}_k = \sigma_k / |\bar{z}_k|$,

$$
c_k = \frac{\bar{z}_k^2}{\bar{z}_k^2 + \sigma_k^2} = \frac{1}{1 + \mathrm{CV}_k^2}, \qquad
c_k > \tfrac{1}{2} \iff \mathrm{CV}_k < 1. \tag{30}
$$

For affine LayerNorm $z_i = \operatorname{diag}(s)\hat{x}_i + \beta$ with $\hat{x}_i = P x_i / \sqrt{\|P x_i\|^2/p + \epsilon_{\rm LN}}$,

$$
\|\hat{x}_i\|^2 = \frac{p \|P x_i\|^2}{\|P x_i\|^2 + p \epsilon_{\rm LN}}, \tag{31}
$$

so whenever total cross-cell variance collapses under nearly constant norm, energy necessarily concentrates into $\|\bar{z}\|^2$ and $\kappa_{\mathrm{const}} \to 1$.

**(ii) Uncentered cosine collapse and $1/\varepsilon$ margin amplification.** For paired views $z_i = \mu + \varepsilon u_i$ and $z_i' = \mu + \varepsilon u_i'$ with $\bar{u} = \bar{u}' = 0$, $\|\mu\| > 0$, and $\varepsilon \max(\|u_i\|, \|u_i'\|) < \|\mu\|/2$, the uncentered cosine loss is uniformly $O(\varepsilon^2)$ and $\kappa_{\mathrm{const}} = 1 - O(\varepsilon^2)$, while centered linear regression $R^2$ onto depth remains *invariant* for every $\varepsilon > 0$. Moreover, for a standardized linear classifier fitted on clean training features ($D_{\sigma(\varepsilon)} = \varepsilon D_{\sigma_u}$), adding a fixed quantization perturbation $\delta_i$ shifts decision logits by

$$
\Delta f_i = \varepsilon^{-1} W_{\rm clf} D_{\sigma_u}^{-1} \delta_i, \tag{32}
$$

magnifying fixed perturbations along classifier margins by $1/\varepsilon$.

**(iii) Irreducible depth lower bound under exact lineage-mean reconstruction.** Let $U_C$ be the cell-type indicator matrix, $P_C = U_C U_C^+$, $M_1 = I - \mathbf{1}\mathbf{1}^\top / n$, $d = M_1 D \neq 0$, $q = P_C d$, $v = (I - P_C) d$, and $\eta_C^2 = \|q\|^2 / \|d\|^2$ (the between-lineage depth variance share, equal to `11.88%` across the ten held-out lung cell types). Whenever $q \in S_+ = \operatorname{col}([\mathbf{1}, Z])$,

$$
R := R^2_{\rm OLS}(Z \to D) = \frac{\|P_S d\|^2}{\|d\|^2}
= \eta_C^2 + \frac{\|P_S v\|^2}{\|d\|^2} \ge \eta_C^2. \tag{33}
$$

More generally, for any representation with $Q = P_{S_+}$ and $R < 1$,

$$
\frac{\|(I - Q) q\|}{\|d\|} \ge \frac{\eta_C (\eta_C - \sqrt{R})_+}{\sqrt{1 - R}}, \tag{34}
$$

showing that forcing $R < \eta_C^2$ necessarily discards part of the lineage-mean depth direction.

**(iv) Lossless high-precision `FC2.bias` absorption.** For any fixed vector $\mu$, reparameterizing $h_i' = h_i - \mu$ and $b_2' = b_2 + W_2 \mu$ satisfies

$$
W_2 h_i' + b_2' = W_2 h_i + b_2 \tag{35}
$$

exactly at every sample in full precision, and eliminates the static weight-error drift $E \mathbb{E}_{\rm cal} h'$ on the calibration distribution whenever $\mu = \mathbb{E}_{\rm cal} h$ (or $E(\mathbb{E}_{\rm cal} h - \mu) = 0$) and $b_2'$ is retained in high precision.

### 15. Training Trajectories, Cross-Architecture Endpoints, and Deterministic Verification

![Supplementary Fig. A2. Three-phase pretraining evolution, Theorem-8 constant-offset collapse trap, 297-donor omitted-depth bounds, and 501k three-seed replication.](anchor_evolution_and_elimination_validation.pdf)

**Round-2 ten-milestone validation MLM trajectories (148,976 train / 1,024 val lung cells, seed `20261205`, GPT-2 `std = 0.02` init, nats).**

| Step | `V0` | `V1` | `V2` | `V3` | `V4` | `V5` | `V6` | `V7` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 9.9701 | 9.1570 | 9.1570 | 9.9703 | 9.1583 | 9.1583 | 9.1583 | 9.1583 |
| 100 | 9.5401 | 9.1265 | 9.1265 | 9.5372 | 9.1290 | 9.1442 | 9.1281 | 9.1528 |
| 250 | 9.1391 | 9.0929 | 9.0930 | 9.1394 | 9.1012 | 9.0410 | 9.1043 | 9.0549 |
| 500 | 9.0025 | 8.6399 | 8.6389 | 9.0090 | 8.6304 | 8.9076 | 8.6572 | 9.0127 |
| 1,000 | 7.4986 | 7.3915 | 7.4411 | 7.3766 | 7.2598 | 7.8847 | 7.2954 | 8.9067 |
| 2,000 | 5.5971 | 6.0161 | 6.0241 | 5.4681 | 5.7356 | 6.3151 | 5.6580 | 8.2266 |
| 4,000 | 4.5358 | 4.9429 | 4.9409 | 4.5190 | 4.5527 | 4.7371 | 4.5292 | 6.2862 |
| 7,000 | 4.2045 | 4.3651 | 4.3494 | 4.2158 | 4.2242 | 4.2980 | 4.2278 | 4.8833 |
| 10,000 | 4.0830 | 4.2130 | 4.1983 | 4.1000 | 4.1033 | 4.1578 | 4.1104 | 4.5610 |
| 12,000 | 4.0526 | 4.1759 | 4.1582 | 4.0712 | 4.0734 | 4.1226 | 4.0789 | 4.4934 |

By step 2,000, `V0` and `V3` already achieve `MeanPool` accuracy `91.27%` and depth $R^2$ `0.9767/0.9796` while L6 isolation is only `6.47×/3.26×`, before symmetry breaking raises L6 isolation to `18.17×/11.51×` at step 4,000 (`21.66×` at step 7,000 in `V3`). At step 12,000, zero-clamping the global CLS peak (`L1 #249` in `V3`, `L2 #110` in `V4`) yields $T_{\rm low-high} = +0.01405$ vs. $+0.00029$ nats (**48.29×** reduction; end-of-training `MASK` frequency correlation `−0.3929` vs. `−0.0646`).

**Complete Round-2 endpoints (`CLS / MeanPool`).**

| Variant | MLM | Zero-depth MLM | BF16 Acc % | Depth $R^2$ | NVFP4 flip % | L6 clinical OLS/LOSO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V0` StdPreLN | 4.0526 | — | 94.36/95.69 | 0.9557/0.9887 | 2.09/1.71 | 6/5 ; 3/2 |
| `V1` VocabPrior | 4.1759 | — | 95.42/95.28 | 0.9663/0.9886 | 3.34/2.68 | 7/7 ; 4/4 |
| `V2` LogitDepthBypass | 4.1582 | 4.1822 | 93.63/95.11 | 0.9306/0.9876 | 4.12/1.55 | 5/5 ; 4/4 |
| `V3` MidFFNCap | 4.0712 | — | 92.30/95.35 | 0.9253/0.9880 | 3.54/1.60 | 3/3 ; 4/2 |
| `V4` BypassPlusCap | 4.0734 | 4.0983 | 94.07/95.14 | 0.9543/0.9872 | 4.04/1.88 | 1/1 ; 6/5 |
| `V5` AnchorFree | 4.1226 | 4.1515 | 69.18/78.82 | 0.1969/0.1219 | 36.22/28.26 | 0/0 ; 0/0 |
| `V6` PairedThinning | 4.0789 | 4.1042 | 93.83/94.66 | 0.9806/0.9844 | 29.77/12.54 | 9/8 ; 5/4 |
| `V7` VarPreservedDeconf | 4.4934 | 4.5470 | 90.82/86.04 | 0.4904/0.5714 | 6.42/7.28 | 6/3 ; 9/6 |

**Constant-offset collapse (`V5`, `V6`) and variance-preserved recovery (`V7`) on 297 donors and cell probes (`CLS / MeanPool`).**

| Variant | Const. energy % | `sd_rms` | Within-type depth $R^2$ | 40% thin cosine | Label agree % | Coherent share $C$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V0` | 41.62/39.28 | 13.67/10.87 | 0.9505/0.9873 | 0.3712/0.9147 | 92.27/93.55 | 0.1781/0.4618 |
| `V1` | 40.60/36.89 | 21.31/11.74 | 0.9623/0.9873 | 0.9108/0.9117 | 93.18/91.00 | 0.3445/0.5132 |
| `V2` | 40.46/36.87 | 16.43/11.95 | 0.9241/0.9860 | 0.5113/0.9042 | 89.27/92.55 | 0.0981/0.4834 |
| `V3` | 39.35/38.88 | 11.80/10.93 | 0.9172/0.9865 | 0.2293/0.9093 | 87.45/90.73 | 0.1409/0.4782 |
| `V4` | 54.63/34.21 | 16.97/10.80 | 0.9490/0.9856 | 0.7323/0.8921 | 91.00/90.36 | 0.2345/0.4433 |
| `V5` | 97.97/98.11 | 4.94/4.80 | 0.2585/0.2778 | 0.8719/0.8764 | 75.91/84.91 | 0.5342/0.5883 |
| `V6` | 99.85/99.75 | 1.58/1.97 | 0.9783/0.9826 | 0.9997/0.9994 | 88.36/84.36 | 0.7882/0.9400 |
| `V7` | 5.71/5.69 | 29.20/29.14 | 0.5439/0.5992 | 0.9964/0.9975 | 89.91/87.64 | 0.4280/0.5150 |

**Layer-wise peak CVs and isolation in Round-2 `V7`.**

| `V7` Layer | CLS peak ch. | CLS abs mean | CLS CV | CLS iso | MeanPool peak ch. | MeanPool CV | MeanPool iso |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 892 | 2.032 | 0.9680 | 6.97 | 543 | 1.0276 | 9.76 |
| 2 | 948 | 1.862 | 1.0805 | 6.63 | 948 | 1.0692 | 7.85 |
| 3 | 469 | 1.829 | 0.9936 | 6.24 | 726 | 1.1242 | 7.03 |
| 4 | 208 | 2.003 | 0.9515 | 6.40 | 208 | 0.9506 | 7.27 |
| 5 | 934 | 1.671 | 1.1891 | 5.47 | 32 | 1.1814 | 5.74 |
| 6 | 585 | 1.696 | 1.0486 | 5.41 | 196 | 1.0459 | 5.49 |

**Deterministic CPU verification.** Running `python check_unified_theory_v3.py` (with `PYTHONUTF8` unset on Windows) independently executes **2,113 named checks** (790 double-precision identities and 1,323 inequality, boundary, precision, and archive-consistency checks) against frozen empirical inputs in `v3_empirical_inputs/`, passing `2,113 / 2,113` with maximum absolute numerical residual $1.83 \times 10^{-14}$ (archived in `unified_theory_v3_results.json`). Full-scale 501,024-cell three-seed replication (`s05/s06/s07`) of `V0`, `V4`, and `V7` is summarized in Main Manuscript Supplementary Table 7 and Supplementary Fig. A2f.
