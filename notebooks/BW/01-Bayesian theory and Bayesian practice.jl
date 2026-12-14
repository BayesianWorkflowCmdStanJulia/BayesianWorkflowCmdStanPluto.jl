### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 081e6b7f-e4c8-43f2-9c6d-634e4b12d58a
using Pkg

# ╔═╡ 220a3758-55a5-4195-9e8d-e7e1e40932f6
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ f5f113fe-5892-4d14-b9df-ccd840f650ed
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ e4e8cc3b-d534-4c9c-9154-a7a81f57d7e4
md" ## Chapter 1 - Bayesian theory and Bayesian practice."

# ╔═╡ 3b34cd72-fba8-43f8-8871-9125e6fa8c48
md" ##### Set page layout for notebook."

# ╔═╡ c087be7c-86be-4700-a181-78a67eb228fb
notebook_layout()

# ╔═╡ 2eb03a2e-6ace-4ae0-bfee-33b2320c5b50
md"
Chapter 1 is mostly conceptual. Its one worked example is in Section 1.3 (*There is no safe haven*): five data points relating the attractiveness of parents to the percentage of girls among their children (Figure 1.1). The book's code for it is `misc/chapter_10/section_10_05/sexratio.R` with the Stan models `sexratio_linear_0.stan` and `sexratio_linear_prior.stan`, used below.
"

# ╔═╡ d847d675-aa8f-412a-8659-77aa6cda6050
md" ### 1.1 Why Bayes? A model can be run in both directions."

# ╔═╡ 2690c9f2-8067-468a-89bd-9f343bc691c3
md"
A Bayesian model defines a joint distribution ``p(y, \theta) = p(\theta) p(y | \theta)``. We can go forward (draw ``\theta`` from the prior, then simulate ``y``) or backward (observe ``y``, then infer ``\theta``). Below, the sex-ratio example goes backward (fit the model to the data) and then forward (simulate data from an assumed parameter value).
"

# ╔═╡ d68fc764-d2d9-4c93-ba9b-caa4cbb56dcc
md" ### 1.3 An example with weak data and strong prior."

# ╔═╡ 7849d81e-02c4-41f2-99e9-9b7863819676
md"
Attractiveness was rated on a five-point scale, coded here as ``x = -2, \ldots, 2``. ``y`` is the percentage of girl births for parents in each category.
"

# ╔═╡ d99dda55-7333-4904-a256-4e4b9e25f9db
sexratio = DataFrame(x = -2.0:2.0, y = [50.0, 44.0, 50.0, 47.0, 56.0])

# ╔═╡ 1ed38c24-8a88-4f6c-83db-a2fcc35c0121
md" #### The two Stan models of the book: flat priors and informative priors."

# ╔═╡ 61e7fa93-4c82-492a-832c-0e254dd0a62e
stan_sexratio_0 = "
data {
  int N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  y ~ normal(a + b*x, sigma);
}
";

# ╔═╡ 31a8c200-a02d-4f13-bcf4-7e3eac16646b
stan_sexratio_prior = "
data {
  int N;
  vector[N] x;
  vector[N] y;
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ normal(a + b*x, sigma);
}
";

# ╔═╡ 60b7c507-ddbc-45f7-9660-7d94de5053f1
begin
	m_sexratio_0 = StanModel("sexratio_linear_0", stan_sexratio_0)
	m_sexratio_prior = StanModel("sexratio_linear_prior", stan_sexratio_prior)
	sexratio_data = (N = nrow(sexratio), x = sexratio.x, y = sexratio.y)
end;

# ╔═╡ ca4c886a-6bd8-4091-9b9d-47b64ea4b897
md" #### Least squares (maximum likelihood, i.e. flat priors)."

# ╔═╡ 5d6d3d60-8277-4a47-bab9-a074c6f41047
md"
With flat priors the posterior mode is the least-squares estimate. CmdStan's optimizer finds it; the closed form ``(X^T X)^{-1} X^T y`` gives the same line.
"

# ╔═╡ 56da30ca-db25-4eb7-ba62-249f77af8143
mle_0 = DataFrame(stan(m_sexratio_0, Optimize(); data = sexratio_data, seed = 123))

# ╔═╡ b60c9350-8e53-4ad6-bc67-30404d56c559
let
	X = [ones(nrow(sexratio)) sexratio.x]
	coefs = X \ sexratio.y
	resid = sexratio.y .- X * coefs
	s = sqrt(sum(abs2, resid) / (nrow(sexratio) - 2))
	se = s .* sqrt.(diag(inv(X' * X)))
	DataFrame(parameter = ["a", "b"], estimate = coefs, std_err = se)
end

# ╔═╡ 5d9f2998-ebde-46d5-8f0d-796cedeed43b
md"
The slope is 1.5 with a standard error of 1.4: with five data points the data say very little about ``b``. Sampling with flat priors gives a posterior for ``b`` that is even wider, because ``\sigma`` is also estimated from these five points.
"

# ╔═╡ 50d14972-7ecc-4ec2-9c73-d4a99d423641
begin
	fit_0 = stan(m_sexratio_0, Sample(); data = sexratio_data, seed = 123)
	post_0 = posterior_df(fit_0)
	model_summary(post_0, [:a, :b, :sigma])
end

# ╔═╡ 2cb9bdd8-c03c-4d76-823f-94b0e76717a3
md" #### Informative prior."

# ╔═╡ 92d8b385-b46b-4796-b9f1-7c107a8dc796
md"
Across many countries the percentage of girl births is very stable, roughly 48.5% to 49%. The book uses

* ``a \sim \text{normal}(48.8, 0.5)``: ``x`` is centered, so ``a`` is the percentage of girls for parents of average attractiveness.
* ``b \sim \text{normal}(0, 0.2)``: no expected sign, and at most about 0.8 percentage points difference between the lowest and highest category.

Note: the book's script `sexratio.R` passes `mu_a = 45.8`; the text (and the figure) use 48.8, as we do here.
"

# ╔═╡ 6bafcace-a7d4-4844-9972-1eaf353749e0
sexratio_prior = (mu_a = 48.8, sigma_a = 0.5, mu_b = 0.0, sigma_b = 0.2);

# ╔═╡ 7d5bb734-ab87-4d2a-88b2-b4a785172f97
begin
	fit_1 = stan(m_sexratio_prior, Sample(); data = merge(sexratio_data, sexratio_prior), seed = 123)
	post_1 = posterior_df(fit_1)
	model_summary(post_1, [:a, :b, :sigma])
end

# ╔═╡ d5817cb0-c93a-4f07-8728-102afac1edf1
fit_summary(fit_1, [:a, :b, :sigma])

# ╔═╡ e8aed460-8441-40d5-b02b-e60bea73d552
md"
The book reports a posterior mean of 0.02 and a standard deviation of 0.20 for ``b``: the data supply very little information compared with the prior.
"

# ╔═╡ 51a382f0-a230-42d2-8f1d-c0780821ccbb
md" #### Figure 1.1"

# ╔═╡ c98ea35a-10fc-47d5-be86-4fc330e70b47
let
	xs = range(-2.2, 2.2; length = 2)
	a_ls, b_ls = mle_0.a[1], mle_0.b[1]
	a_b, b_b = median(post_1.a), median(post_1.b)
	f = Figure(; size = (1100, 450))
	for (i, (title, a, b, ypos)) in enumerate([
			("Least-squares estimate", a_ls, b_ls, 49.2),
			("Bayes estimate with informative prior", a_b, b_b, 45.0)])
		ax = Axis(f[1, i]; title, xlabel = "Attractiveness of parent",
			ylabel = "Percentage of girl babies",
			yticks = ([45, 50, 55], ["45%", "50%", "55%"]))
		ylims!(ax, 43, 57)
		scatter!(ax, sexratio.x, sexratio.y; color = :black)
		lines!(ax, xs, a .+ b .* xs; color = :blue, linewidth = 2)
		text!(ax, 0.3, ypos; text = "y = $(round(a; digits = 1)) + $(round(b; digits = 2)) x", color = :blue)
	end
	f
end

# ╔═╡ d6b5f947-ba7e-491a-857f-1bda7908c189
md" #### Posterior uncertainty under both priors."

# ╔═╡ 3d14b7c7-98a7-401d-8e86-a88d1669822b
let
	xs = range(-2.2, 2.2; length = 2)
	f = Figure(; size = (1100, 800))
	for (row, (post, label)) in enumerate([(post_0, "flat priors"), (post_1, "informative prior")])
		ax = Axis(f[row, 1]; title = "Posterior draws of (a, b), $(label)", xlabel = "a", ylabel = "b")
		limits!(ax, 35, 65, -8, 8)
		scatter!(ax, post.a[1:400], post.b[1:400]; color = (:black, 0.4), markersize = 4)
		ax = Axis(f[row, 2]; title = "100 posterior regression lines, $(label)",
			xlabel = "Attractiveness of parent", ylabel = "Percentage of girl babies")
		ylims!(ax, 40, 60)
		for i in 1:100
			lines!(ax, xs, post.a[i] .+ post.b[i] .* xs; color = (:grey, 0.3))
		end
		scatter!(ax, sexratio.x, sexratio.y; color = :black)
	end
	f
end

# ╔═╡ ec313d7b-d498-4e26-8f30-57b2292fca5d
md" #### Going forward: data simulated with no effect at all."

# ╔═╡ c9205f46-d5ce-440d-90a7-cb717d703481
md"
The other direction of the model. Assume there is no effect (every category has a probability of 0.488 of a girl), split the 2792 parents over the five categories as in the survey, and simulate the percentages of girls (this simulation is also in `sexratio.R`). Fitting a least-squares line to each simulated dataset shows how easily five noisy percentages produce slopes like the one in the data.
"

# ╔═╡ e75ead69-d491-47e6-bb68-3ac81a4d28fd
begin
	Random.seed!(123)
	n_cat = round.(Int, 2792 .* [0.02, 0.05, 0.45, 0.37, 0.11])
	p_girl = 0.488
	n_sims = 1000
	y_sim = [100 .* rand.(Binomial.(n_cat, p_girl)) ./ n_cat for _ in 1:n_sims]
	X_sim = [ones(5) collect(-2.0:2.0)]
	b_sim = [(X_sim \ y)[2] for y in y_sim]
end;

# ╔═╡ b76a4fde-4800-4b94-b581-4cdca6202635
let
	f = Figure(; size = (1100, 700))
	for k in 1:20
		ax = Axis(f[fldmod1(k, 5)...]; yticks = ([45, 50, 55], ["45%", "50%", "55%"]))
		ylims!(ax, 43, 57)
		scatter!(ax, -2:2, y_sim[k]; color = :black, markersize = 6)
		c = X_sim \ y_sim[k]
		lines!(ax, [-2, 2], c[1] .+ c[2] .* [-2, 2]; color = :blue)
	end
	f
end

# ╔═╡ 5a5b1aaa-b8bd-432d-9151-56cf411da9a4
(sd_slope_no_effect = std(b_sim), share_slope_above_1_5 = mean(abs.(b_sim) .>= 1.5))

# ╔═╡ 6a78d26e-9766-4785-99d6-577cd1bd3592
md" ### Exercise 1.3(b): sensitivity to the prior scale."

# ╔═╡ c5d4bf65-c21e-4ace-91dd-e8ee5c1a6785
md"
Refit the model for a range of prior scales for ``b`` and plot the posterior mean and 90% interval of ``b`` against the scale. With a small scale the prior dominates; only with very wide priors do we get back to the least-squares estimate and its large uncertainty.
"

# ╔═╡ 72314753-7dcb-44c7-817d-f227d4f31eba
sens = let
	scales = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
	rows = map(scales) do s
		data = merge(sexratio_data, (mu_a = 48.8, sigma_a = 0.5, mu_b = 0.0, sigma_b = s))
		b = posterior_df(stan(m_sexratio_prior, Sample(); data, seed = 123)).b
		(sigma_b = s, mean = mean(b), q05 = quantile(b, 0.05), q95 = quantile(b, 0.95))
	end
	DataFrame(rows)
end

# ╔═╡ eb1cc782-c674-46b3-a43c-2e6feb3abce2
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xscale = log10, xlabel = "Prior scale of b, sigma_b",
		ylabel = "Posterior of b", title = "Posterior mean and 90% interval of the slope b")
	band!(ax, sens.sigma_b, sens.q05, sens.q95; color = (:blue, 0.2))
	lines!(ax, sens.sigma_b, sens.mean; color = :blue)
	scatter!(ax, sens.sigma_b, sens.mean; color = :blue)
	hlines!(ax, [mle_0.b[1]]; color = :black, linestyle = :dash)
	text!(ax, 0.06, mle_0.b[1] + 0.1; text = "least-squares estimate")
	f
end

# ╔═╡ Cell order:
# ╠═081e6b7f-e4c8-43f2-9c6d-634e4b12d58a
# ╠═220a3758-55a5-4195-9e8d-e7e1e40932f6
# ╠═f5f113fe-5892-4d14-b9df-ccd840f650ed
# ╟─e4e8cc3b-d534-4c9c-9154-a7a81f57d7e4
# ╟─3b34cd72-fba8-43f8-8871-9125e6fa8c48
# ╠═c087be7c-86be-4700-a181-78a67eb228fb
# ╟─2eb03a2e-6ace-4ae0-bfee-33b2320c5b50
# ╟─d847d675-aa8f-412a-8659-77aa6cda6050
# ╟─2690c9f2-8067-468a-89bd-9f343bc691c3
# ╟─d68fc764-d2d9-4c93-ba9b-caa4cbb56dcc
# ╟─7849d81e-02c4-41f2-99e9-9b7863819676
# ╠═d99dda55-7333-4904-a256-4e4b9e25f9db
# ╟─1ed38c24-8a88-4f6c-83db-a2fcc35c0121
# ╠═61e7fa93-4c82-492a-832c-0e254dd0a62e
# ╠═31a8c200-a02d-4f13-bcf4-7e3eac16646b
# ╠═60b7c507-ddbc-45f7-9660-7d94de5053f1
# ╟─ca4c886a-6bd8-4091-9b9d-47b64ea4b897
# ╟─5d6d3d60-8277-4a47-bab9-a074c6f41047
# ╠═56da30ca-db25-4eb7-ba62-249f77af8143
# ╠═b60c9350-8e53-4ad6-bc67-30404d56c559
# ╟─5d9f2998-ebde-46d5-8f0d-796cedeed43b
# ╠═50d14972-7ecc-4ec2-9c73-d4a99d423641
# ╟─2cb9bdd8-c03c-4d76-823f-94b0e76717a3
# ╟─92d8b385-b46b-4796-b9f1-7c107a8dc796
# ╠═6bafcace-a7d4-4844-9972-1eaf353749e0
# ╠═7d5bb734-ab87-4d2a-88b2-b4a785172f97
# ╠═d5817cb0-c93a-4f07-8728-102afac1edf1
# ╟─e8aed460-8441-40d5-b02b-e60bea73d552
# ╟─51a382f0-a230-42d2-8f1d-c0780821ccbb
# ╠═c98ea35a-10fc-47d5-be86-4fc330e70b47
# ╟─d6b5f947-ba7e-491a-857f-1bda7908c189
# ╠═3d14b7c7-98a7-401d-8e86-a88d1669822b
# ╟─ec313d7b-d498-4e26-8f30-57b2292fca5d
# ╟─c9205f46-d5ce-440d-90a7-cb717d703481
# ╠═e75ead69-d491-47e6-bb68-3ac81a4d28fd
# ╠═b76a4fde-4800-4b94-b581-4cdca6202635
# ╠═5a5b1aaa-b8bd-432d-9151-56cf411da9a4
# ╟─6a78d26e-9766-4785-99d6-577cd1bd3592
# ╟─c5d4bf65-c21e-4ace-91dd-e8ee5c1a6785
# ╠═72314753-7dcb-44c7-817d-f227d4f31eba
# ╠═eb1cc782-c674-46b3-a43c-2e6feb3abce2
