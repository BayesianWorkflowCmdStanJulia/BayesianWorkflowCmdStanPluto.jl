### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 30db663e-3549-489f-94ee-4d01614cc4ad
using Pkg

# ╔═╡ 8bfd245d-52d3-4629-a348-097399ea86b8
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 3c800375-0d48-45d7-bed2-5f079aebe145
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ b457b0af-2f3b-4fbc-88f9-0a7d98ddf0a6
md" ## Chapter 5.11 - Building statistical models: exercises."

# ╔═╡ 3f4cd292-5ad5-4728-8780-f96b808afdc1
md" ##### Set page layout for notebook."

# ╔═╡ 64036617-b086-4673-b09c-74fa7d170f7e
notebook_layout()

# ╔═╡ f1e480c5-d87c-4e0c-82f8-67ed86e343da
md"""
Worked versions of three exercises from Section 5.11: the joint distribution implied by two `~` statements (5.2), rounded measurements (5.8), and the beta-blocker experiment (5.13). These are not in the book's code.
"""

# ╔═╡ 07dc1086-2148-479c-9aa9-0729661491c6
md" ### Exercise 5.2: two conditional-looking statements."

# ╔═╡ 7e485dec-e0b6-4fbd-adb6-2fb20a5087af
md"
The program adds ``-\frac{1}{2}(x - y/2)^2 - \frac{1}{2}(y - x/2)^2`` to the target. Expanding, the log density is ``-\frac{1}{2}(1.25 x^2 - 2 x y + 1.25 y^2)``: a bivariate normal with mean 0 and precision matrix ``\begin{pmatrix} 1.25 & -1 \\ -1 & 1.25 \end{pmatrix}``, so the covariance matrix is its inverse.
"

# ╔═╡ a06fe128-ffed-420b-b600-2a0bbb0fd184
Σ_analytic = inv([1.25 -1.0; -1.0 1.25])

# ╔═╡ 6f090597-6a15-4dd0-bc8e-ea6ee58d2332
stan_two_statements = "
parameters {
  real x, y;
}
model {
  x ~ normal(0.5 * y, 1);
  y ~ normal(0.5 * x, 1);
}
";

# ╔═╡ c0ffcece-59df-47d6-8efb-bcbf553f9893
begin
	post_xy = posterior_df(stan(StanModel("two_statements", stan_two_statements), Sample(; num_samples = 5000); seed = 1))
	(mean = [mean(post_xy.x), mean(post_xy.y)], covariance = cov([post_xy.x post_xy.y]))
end

# ╔═╡ 63328fbd-1613-45eb-94d6-8c23a91bca5b
md"
(c) A joint distribution with conditionals ``x|y \sim \text{normal}(0.5 y, 1)`` and ``y|x \sim \text{normal}(0.5 x, 1)`` exists, but it is a different one: a bivariate normal with variances ``v`` and correlation ``\rho`` has conditional slope ``\rho = 0.5`` and conditional variance ``v(1 - \rho^2) = 1``, so ``v = 4/3`` and the covariance is ``2/3``. The Stan program multiplies the two conditional densities, which does not give a joint density whose conditionals are those densities. A Gibbs sampler that draws from the two conditionals in turn finds the compatible joint distribution:
"

# ╔═╡ a7ae7e01-f12a-4846-abff-3d95bfdc7c9f
let
	rng = Xoshiro(2)
	x, y = 0.0, 0.0
	draws = zeros(100_000, 2)
	for i in 1:100_000
		x = 0.5y + randn(rng)
		y = 0.5x + randn(rng)
		draws[i, :] .= (x, y)
	end
	(gibbs_covariance = cov(draws), compatible_joint = [4/3 2/3; 2/3 4/3])
end

# ╔═╡ ef0d0255-3e66-481a-95a2-7ce947ab1e46
md" ### Exercise 5.8: rounded measurements."

# ╔═╡ c1e79bee-902d-4820-b7a0-e60c90233a53
md"
Five weighings of an object of 70.33 kg on a scale with measurement sd 0.04 kg, recorded to the nearest 0.1 kg. Priors: ``\mu \sim \text{normal}(50, 25)`` (pretty sure below 100 kg) and ``\sigma \sim \text{normal}^+(0, 0.5)`` (measurement variability below 1 kg). The rounding model gives each recorded value ``y`` the probability that the unrounded measurement falls in ``(y - 0.05, y + 0.05)``; its generated quantities predict 5 more recorded measurements.
"

# ╔═╡ a9ebd464-d4d2-4c0c-93cd-32b8911567f6
y_rounded = let rng = Xoshiro(3)
	round.(70.33 .+ 0.04 .* randn(rng, 5); digits = 1)
end

# ╔═╡ 178600b5-3077-4997-8f24-30b713bf21d1
stan_exact = "
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real<lower=0> mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(50, 25);
  sigma ~ normal(0, 0.5);
  y ~ normal(mu, sigma);
}
";

# ╔═╡ 6a18c116-4fdb-40cf-ab14-24ec37fb6a5d
stan_rounded = "
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real<lower=0> mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(50, 25);
  sigma ~ normal(0, 0.5);
  for (n in 1:N)
    target += log_diff_exp(normal_lcdf(y[n] + 0.05 | mu, sigma),
                           normal_lcdf(y[n] - 0.05 | mu, sigma));
}
generated quantities {
  array[5] real y_pred;
  for (i in 1:5)
    y_pred[i] = round(10 * normal_rng(mu, sigma)) / 10;
}
";

# ╔═╡ 917ce421-960a-4772-ad97-96fb34eec447
begin
	data_rounded = (N = 5, y = y_rounded)
	fit_exact = stan(StanModel("exact", stan_exact), Sample(); data = data_rounded, seed = 1)
	fit_rounded = stan(StanModel("rounded", stan_rounded), Sample(; delta = 0.95); data = data_rounded, seed = 1)
	vcat(insertcols!(fit_summary(fit_exact, [:mu, :sigma])[:, [:name, :Mean, Symbol("5%"), Symbol("95%")]], 1, :model => "treated as exact"),
		insertcols!(fit_summary(fit_rounded, [:mu, :sigma])[:, [:name, :Mean, Symbol("5%"), Symbol("95%")]], 1, :model => "rounding modeled"))
end

# ╔═╡ 35b5adb8-06f1-4e78-bef0-2df5ea284356
md"
The true ``\sigma`` is 0.04. Treating the rounded values as exact counts the rounding error (sd ``0.1/\sqrt{12} \approx 0.03``) as measurement variation; the rounding model's estimate of ``\sigma`` is smaller and its interval reaches lower. Had all five recorded values been equal, the exact model would break down: its posterior would pile up at ``\sigma = 0``. Predicted recorded values from the rounding model:
"

# ╔═╡ bbbba742-1658-4a2e-ac44-0ca8a48d5c96
let
	post = posterior_df(fit_rounded)
	countmap(round.(vec(Matrix(post[:, ["y_pred.$i" for i in 1:5]])); digits = 1))
end

# ╔═╡ 5519e556-4928-4eb7-9e77-bf70601f461b
md" ### Exercise 5.13: beta-blockers."

# ╔═╡ ca783136-42e0-4fe5-abb9-141ba5b5a646
md"
43 of 364 patients died in the control group and 27 of 391 in the treatment group. Independent beta priors on the two death probabilities, and the odds ratio ``(p_1/(1-p_1)) / (p_0/(1-p_0))`` in the generated quantities.
"

# ╔═╡ bb31cfaa-20a4-4bdd-924f-c0d5a6153d0f
stan_beta_blockers = "
data {
  int<lower=0> n0, y0, n1, y1;
  real<lower=0> alpha, beta;
}
parameters {
  real<lower=0, upper=1> p0, p1;
}
model {
  p0 ~ beta(alpha, beta);
  p1 ~ beta(alpha, beta);
  y0 ~ binomial(n0, p0);
  y1 ~ binomial(n1, p1);
}
generated quantities {
  real odds_ratio = (p1 / (1 - p1)) / (p0 / (1 - p0));
}
";

# ╔═╡ 4cc37b4b-6224-43c0-9085-5eaa4e803fea
let
	m = StanModel("beta_blockers", stan_beta_blockers)
	priors = ["uniform, beta(1, 1)" => (1.0, 1.0), "Jeffreys, beta(0.5, 0.5)" => (0.5, 0.5),
		"informative, beta(2, 18): mean 0.1" => (2.0, 18.0), "strong, beta(10, 10): mean 0.5" => (10.0, 10.0)]
	rows = map(priors) do (name, (a, b))
		or = posterior_df(stan(m, Sample(); data = (n0 = 364, y0 = 43, n1 = 391, y1 = 27, alpha = a, beta = b), seed = 1)).odds_ratio
		(prior = name, median_OR = median(or), q025 = quantile(or, 0.025), q975 = quantile(or, 0.975), pr_OR_below_1 = mean(or .< 1))
	end
	DataFrame(rows)
end

# ╔═╡ 3e7f2bec-1acb-4d7a-90e5-2c6ac017d027
md"
With several hundred patients per group the inference hardly depends on reasonable priors: the odds ratio is about 0.55, with a 95% interval of roughly 0.33 to 0.9. Only a prior that is both strong and far from the data (a death rate around 50%) moves it noticeably.
"

# ╔═╡ Cell order:
# ╠═30db663e-3549-489f-94ee-4d01614cc4ad
# ╠═8bfd245d-52d3-4629-a348-097399ea86b8
# ╠═3c800375-0d48-45d7-bed2-5f079aebe145
# ╟─b457b0af-2f3b-4fbc-88f9-0a7d98ddf0a6
# ╟─3f4cd292-5ad5-4728-8780-f96b808afdc1
# ╠═64036617-b086-4673-b09c-74fa7d170f7e
# ╟─f1e480c5-d87c-4e0c-82f8-67ed86e343da
# ╟─07dc1086-2148-479c-9aa9-0729661491c6
# ╟─7e485dec-e0b6-4fbd-adb6-2fb20a5087af
# ╠═a06fe128-ffed-420b-b600-2a0bbb0fd184
# ╠═6f090597-6a15-4dd0-bc8e-ea6ee58d2332
# ╠═c0ffcece-59df-47d6-8efb-bcbf553f9893
# ╟─63328fbd-1613-45eb-94d6-8c23a91bca5b
# ╠═a7ae7e01-f12a-4846-abff-3d95bfdc7c9f
# ╟─ef0d0255-3e66-481a-95a2-7ce947ab1e46
# ╟─c1e79bee-902d-4820-b7a0-e60c90233a53
# ╠═a9ebd464-d4d2-4c0c-93cd-32b8911567f6
# ╠═178600b5-3077-4997-8f24-30b713bf21d1
# ╠═6a18c116-4fdb-40cf-ab14-24ec37fb6a5d
# ╠═917ce421-960a-4772-ad97-96fb34eec447
# ╟─35b5adb8-06f1-4e78-bef0-2df5ea284356
# ╠═bbbba742-1658-4a2e-ac44-0ca8a48d5c96
# ╟─5519e556-4928-4eb7-9e77-bf70601f461b
# ╟─ca783136-42e0-4fe5-abb9-141ba5b5a646
# ╠═bb31cfaa-20a4-4bdd-924f-c0d5a6153d0f
# ╠═4cc37b4b-6224-43c0-9085-5eaa4e803fea
# ╟─3e7f2bec-1acb-4d7a-90e5-2c6ac017d027
