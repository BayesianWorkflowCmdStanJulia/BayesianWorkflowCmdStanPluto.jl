### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 458521f9-072d-4c9b-8a81-516e77696764
using Pkg

# ╔═╡ e7868f70-7376-438d-b717-d1013bc4c510
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 884dd291-ea3a-4860-9a8c-d9dec61248a3
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ d8c9bf57-ad7b-4025-a67c-d2f99175a8e4
md" ## Chapter 6.2 - Using simulations: point estimates and uncertainties."

# ╔═╡ 701ea44c-7d8b-4638-819b-119ef3959483
md" ##### Set page layout for notebook."

# ╔═╡ 8c1f60c6-8972-4f10-85e3-84130f34f489
notebook_layout()

# ╔═╡ 02aa1521-f93c-41fa-b798-20ff49e8b239
md"""
Section 6.2 of the book, following `misc/chapter_06/section_06_02` and its three Stan programs for the rat poison (bioassay) data of Chapter 3: the posterior mode versus posterior draws, the posterior mean curve versus the curve at the posterior mean (Figure 6.2), and univariate summaries.
"""

# ╔═╡ 765053e5-368b-4cd9-aa54-a69f623dbc03
begin
	rats = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)
	rats_data = (J = nrow(rats), x = rats.dose, n = rats.batch_size, y = rats.deaths)
end

# ╔═╡ 8f4b8584-78fe-4e28-8abd-b13ebba86cd6
stan_logistic_1 = "
data {
  int J;  
  vector[J] x;
  array[J] int n, y;
}
parameters {
  real a, b;
}
model {
  y ~ binomial_logit(n, a + b*x);
}
";

# ╔═╡ 74f837ee-b1f4-4e2c-9ed6-4f871c619a00
stan_logistic_2 = "
data {
  int J;  
  vector[J] x;
  array[J] int n, y;
  real mu_a, mu_b, sigma_a, sigma_b;
}
parameters {
  real a, b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ binomial_logit(n, a + b*x);
}
";

# ╔═╡ d83410ab-3c8f-47fd-afa1-fca0b5061ef8
stan_logistic_3 = "
data {
  int J;  
  vector[J] x;
  array[J] int n, y;
  real mu_a, mu_b, sigma_a, sigma_b;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ binomial_logit(n, a + b*x);
}
";

# ╔═╡ 21903ec6-4d74-4d13-90ca-524d364d5d61
md" ### Flat prior: the posterior mode (maximum likelihood) and the posterior draws."

# ╔═╡ 88a6927f-365c-431d-8063-505e878a2a95
begin
	m_1 = StanModel("logistic_1", stan_logistic_1)
	fit_1 = stan(m_1, Sample(); data = rats_data, seed = 1)
	mle_1 = stan(m_1, Optimize(); data = rats_data, seed = 1)
	(summary = fit_summary(fit_1, [:a, :b])[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%")]],
	 mode = DataFrame(mle_1)[1, [:a, :b]])
end

# ╔═╡ c83ab7f0-a726-4815-ba1e-69e0a18f8d64
function curves_plot(post, a_hat, b_hat, title)
	f = Figure(; size = (650, 380))
	ax = Axis(f[1, 1]; title, xlabel = "dose (log g/ml)", ylabel = "Pr (death)")
	xs = range(-1, 1; length = 100)
	for s in rand(Xoshiro(5), 1:nrow(post), 20)
		lines!(ax, xs, logistic.(post.a[s] .+ post.b[s] .* xs); color = (:red, 0.5), linewidth = 0.5)
	end
	lines!(ax, xs, logistic.(a_hat .+ b_hat .* xs); color = :blue, linewidth = 2)
	scatter!(ax, rats.dose, rats.deaths ./ rats.batch_size; color = :black, markersize = 12)
	f
end;

# ╔═╡ 1316d9ce-1ebf-4198-8991-68f9cd41bf93
curves_plot(posterior_df(fit_1), DataFrame(mle_1).a[1], DataFrame(mle_1).b[1], "Flat prior: 20 posterior draws (red) and the posterior mode (blue)")

# ╔═╡ 94395999-272d-4761-8618-5af515e0ecd3
md" ### Weakly informative prior, normal(0, 5) on ``a`` and ``b``."

# ╔═╡ 128a7ca1-a8a3-47e2-a2c7-92fdd803e72e
begin
	prior_5 = (mu_a = 0.0, mu_b = 0.0, sigma_a = 5.0, sigma_b = 5.0)
	fit_2 = stan(StanModel("logistic_2", stan_logistic_2), Sample(); data = merge(rats_data, prior_5), seed = 1)
	post_2 = posterior_df(fit_2)
	fit_summary(fit_2, [:a, :b])[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%")]]
end

# ╔═╡ 94b0195f-ac14-44fe-b5ce-51147f8ba062
curves_plot(post_2, mean(post_2.a), mean(post_2.b), "normal(0, 5) priors: posterior draws and the curve at the posterior mean")

# ╔═╡ 29dfaa13-fa9e-4817-865d-dadd61c8cd39
md" ### Constraining the slope to be positive."

# ╔═╡ 93cdfcbc-b446-4010-a447-aca82792d10a
md"
`logistic_3.stan` declares `real<lower=0> b`: the toxin cannot make death less likely.
"

# ╔═╡ a07f581a-cead-4b80-a53e-bd6f5deb482a
begin
	fit_3 = stan(StanModel("logistic_3", stan_logistic_3), Sample(); data = merge(rats_data, prior_5), seed = 1)
	post_3 = posterior_df(fit_3)
	fit_summary(fit_3, [:a, :b])[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%")]]
end

# ╔═╡ 74a7b961-de5c-453d-b079-4b9a0f6f4a19
md" #### Figure 6.2: (a) posterior draws and the posterior mean of ``(a, b)``; (b) the curve at the posterior mean (blue) and the posterior mean of the curve, ``E(y | x, \text{data})`` (red)."

# ╔═╡ 3a1498e6-d92f-4b38-a608-00fd528675ee
let
	xs = range(-1, 1; length = 201)
	Ey = [mean(logistic.(post_3.a .+ post_3.b .* x)) for x in xs]
	f = Figure(; size = (1100, 420))
	ax = Axis(f[1, 1]; xlabel = "a", ylabel = "b", aspect = 1)
	scatter!(ax, post_3.a, post_3.b; color = (:red, 0.3), markersize = 2)
	scatter!(ax, [mean(post_3.a)], [mean(post_3.b)]; color = :blue, markersize = 14)
	ax = Axis(f[1, 2]; xlabel = "dose (log g/ml)", ylabel = "Pr (death)")
	lines!(ax, xs, logistic.(mean(post_3.a) .+ mean(post_3.b) .* xs); color = :blue, label = "logit⁻¹(â + b̂ x)")
	lines!(ax, xs, Ey; color = :red, label = "E(y | x, data)")
	scatter!(ax, rats.dose, rats.deaths ./ rats.batch_size; color = :black, markersize = 12)
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 2eb92c62-64ae-4f3a-a6a4-390c15c79090
md"
The posterior mean curve is shallower than the curve at the posterior mean of the parameters, because the inverse logit is nonlinear: simulate first, summarize last.
"

# ╔═╡ 04d9269f-4e2f-460c-a076-28143375edbd
md" ### Univariate summaries."

# ╔═╡ c5336ee0-a457-45dc-b77a-c038402a0537
md"
Mean and sd, median and mad sd (``1.483 \times`` the median absolute deviation), the central 90% interval and the shortest 90% interval of the slope. The posterior of ``b`` is skewed, so the summaries differ; the shortest interval sits lower than the central one.
"

# ╔═╡ d7272c91-843e-46dc-999e-08818abd297a
let
	b = post_3.b
	(mean = mean(b), sd = std(b), median = median(b), mad_sd = 1.483 * median(abs.(b .- median(b))),
	 central_90 = quantile(b, [0.05, 0.95]), shortest_90 = hpdi(b; alpha = 0.10))
end

# ╔═╡ 497f322f-ecfa-42c4-93e2-a8288956b6ee
md"
For a parameter whose posterior butts up against a boundary, the central interval never reaches the boundary, while the shortest interval can. The LD50 does not; a good example is the amount of between-group variation in a hierarchical model with few groups, such as ``\tau`` in the 8 schools model:
"

# ╔═╡ 68ec4dbc-f061-43c2-b205-3826a90a3b19
stan_schools = "
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] eta;
}
model {
  eta ~ std_normal();
  y ~ normal(mu + tau * eta, sigma);
}
";

# ╔═╡ f35bb614-6ba6-40cc-8cc3-f88c848416d7
let
	schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame)
	tau = posterior_df(stan(StanModel("eight_schools", stan_schools), Sample(; delta = 0.95);
		data = (J = 8, y = schools.y, sigma = schools.sigma), seed = 1)).tau
	(central_90 = quantile(tau, [0.05, 0.95]), shortest_90 = hpdi(tau; alpha = 0.10))
end

# ╔═╡ Cell order:
# ╠═458521f9-072d-4c9b-8a81-516e77696764
# ╠═e7868f70-7376-438d-b717-d1013bc4c510
# ╠═884dd291-ea3a-4860-9a8c-d9dec61248a3
# ╟─d8c9bf57-ad7b-4025-a67c-d2f99175a8e4
# ╟─701ea44c-7d8b-4638-819b-119ef3959483
# ╠═8c1f60c6-8972-4f10-85e3-84130f34f489
# ╟─02aa1521-f93c-41fa-b798-20ff49e8b239
# ╠═765053e5-368b-4cd9-aa54-a69f623dbc03
# ╠═8f4b8584-78fe-4e28-8abd-b13ebba86cd6
# ╠═74f837ee-b1f4-4e2c-9ed6-4f871c619a00
# ╠═d83410ab-3c8f-47fd-afa1-fca0b5061ef8
# ╟─21903ec6-4d74-4d13-90ca-524d364d5d61
# ╠═88a6927f-365c-431d-8063-505e878a2a95
# ╠═c83ab7f0-a726-4815-ba1e-69e0a18f8d64
# ╠═1316d9ce-1ebf-4198-8991-68f9cd41bf93
# ╟─94395999-272d-4761-8618-5af515e0ecd3
# ╠═128a7ca1-a8a3-47e2-a2c7-92fdd803e72e
# ╠═94b0195f-ac14-44fe-b5ce-51147f8ba062
# ╟─29dfaa13-fa9e-4817-865d-dadd61c8cd39
# ╟─93cdfcbc-b446-4010-a447-aca82792d10a
# ╠═a07f581a-cead-4b80-a53e-bd6f5deb482a
# ╟─74a7b961-de5c-453d-b079-4b9a0f6f4a19
# ╠═3a1498e6-d92f-4b38-a608-00fd528675ee
# ╟─2eb92c62-64ae-4f3a-a6a4-390c15c79090
# ╟─04d9269f-4e2f-460c-a076-28143375edbd
# ╟─c5336ee0-a457-45dc-b77a-c038402a0537
# ╠═d7272c91-843e-46dc-999e-08818abd297a
# ╟─497f322f-ecfa-42c4-93e2-a8288956b6ee
# ╠═68ec4dbc-f061-43c2-b205-3826a90a3b19
# ╠═f35bb614-6ba6-40cc-8cc3-f88c848416d7
