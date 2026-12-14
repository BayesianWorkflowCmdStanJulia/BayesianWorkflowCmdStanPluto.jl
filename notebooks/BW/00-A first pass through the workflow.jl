### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ d83e6e31-d096-4982-8c41-df07ec42a2e7
using Pkg

# ╔═╡ c5a8d624-9491-4214-b27b-3568d80452d4
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ a2770abc-53ca-4c02-8735-9b2caf67ec70
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ ffaa0384-59b2-4ff3-8690-bef3e055e614
md" ## 00 - A first pass through the workflow."

# ╔═╡ 5f42ba3f-1a79-4fa9-b40f-c7aab921636e
md" ##### Set page layout for notebook."

# ╔═╡ 4660c761-678b-451d-af1a-e352b939310b
notebook_layout()

# ╔═╡ 1bc42b3b-d6c3-42fc-9216-ae0263e36f42
md"
This notebook steps once through the workflow on simulated data: simulate data from a known model, check the priors by simulation, fit the model with Stan, check the computation, check the fit against the data, and estimate out-of-sample predictive performance with PSIS-LOO.
"

# ╔═╡ 9d3956bf-daf8-4561-86aa-20c606c1cbd8
md" #### Simulate data from a known model."

# ╔═╡ dd966271-9f26-4056-a4bd-aab1a66219d6
begin
	Random.seed!(1)
	N = 100
	x = randn(N)
	true_pars = (a = 1.0, b = 0.5, sigma = 0.8)
	y = true_pars.a .+ true_pars.b .* x .+ true_pars.sigma .* randn(N)
	df = DataFrame(; x, y)
end;

# ╔═╡ a90062e0-432c-4fc3-9232-95354d999068
md" #### Prior predictive check."

# ╔═╡ 52d882a8-fd52-44c9-8618-d8d4cacba171
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "100 regression lines drawn from the priors", xlabel = "x", ylabel = "y")
	xs = range(-3, 3; length = 2)
	for _ in 1:100
		a, b = rand(Normal(0, 2)), rand(Normal(0, 1))
		lines!(ax, xs, a .+ b .* xs; color = (:grey, 0.4))
	end
	scatter!(ax, df.x, df.y; color = :darkblue)
	f
end

# ╔═╡ fd963f07-d4dd-41e4-9ad0-abdef4e4cb5d
md" #### The Stan model."

# ╔═╡ 868b57bd-1d79-4c54-8272-a4407338668e
stan_linreg = "
data {
  int N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 2);
  b ~ normal(0, 1);
  sigma ~ exponential(1);
  y ~ normal(a + b * x, sigma);
}
generated quantities {
  vector[N] log_lik;
  array[N] real y_rep;
  for (i in 1:N) {
    log_lik[i] = normal_lpdf(y[i] | a + b * x[i], sigma);
    y_rep[i] = normal_rng(a + b * x[i], sigma);
  }
}
";

# ╔═╡ 0d6e0006-bf1d-4ad2-82f9-6a11f616b85c
begin
	m_linreg = StanModel("linreg", stan_linreg)
	fit_linreg = stan(m_linreg, Sample(); data = (; N, x = df.x, y = df.y), seed = 1)
end;

# ╔═╡ 0c8879e4-411d-4d1a-959b-f49d802d0f55
md" #### Check the computation."

# ╔═╡ 88e2c94e-ad35-475c-949a-ce4cd30a5d57
fit_summary(fit_linreg, [:a, :b, :sigma])

# ╔═╡ a150dd1f-eff1-40f6-b6a5-61accf821bdf
post = posterior_df(fit_linreg);

# ╔═╡ 854824e6-2d70-403b-88bf-f45dc7f6de46
trankplot(post, "b")

# ╔═╡ 28b8b7e7-8d97-448d-9777-159582ccd140
plot_chains(post, [:a, :b, :sigma])

# ╔═╡ 09e7f007-8d42-4e80-a5f1-c81abb652545
md" #### Compare the estimates with the values used to simulate the data."

# ╔═╡ d7e07781-3aac-40f0-a58f-430837d73be0
let
	ms = model_summary(post, [:a, :b, :sigma])
	ms.true_value = [true_pars.a, true_pars.b, true_pars.sigma]
	ms
end

# ╔═╡ 2e1016c9-f2cf-4147-9834-b8a176d88502
md" #### Posterior predictive check."

# ╔═╡ 937b24e8-f716-419e-871a-81314254d702
let
	y_rep = Matrix(select(post, r"^y_rep"))
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Density of y (black) and of 50 replicated data sets (grey)", xlabel = "y")
	for i in 1:50
		density!(ax, y_rep[i, :]; color = :transparent, strokecolor = (:grey, 0.4), strokewidth = 1)
	end
	density!(ax, df.y; color = :transparent, strokecolor = :black, strokewidth = 3)
	f
end

# ╔═╡ 6d7680e3-a088-4be3-9a40-acbfbeafe41f
md" #### Estimate out-of-sample predictive performance with PSIS-LOO."

# ╔═╡ e2ff8ba9-dfad-4741-8eea-ad59532c16a3
let
	log_lik = Matrix(select(post, r"^log_lik"))
	loo, loos, ks = psisloo(log_lik)
	(; elpd_loo = loo, pareto_k = pk_qualify(ks), waic = waic(log_lik).WAIC)
end

# ╔═╡ Cell order:
# ╠═d83e6e31-d096-4982-8c41-df07ec42a2e7
# ╠═c5a8d624-9491-4214-b27b-3568d80452d4
# ╠═a2770abc-53ca-4c02-8735-9b2caf67ec70
# ╟─ffaa0384-59b2-4ff3-8690-bef3e055e614
# ╟─5f42ba3f-1a79-4fa9-b40f-c7aab921636e
# ╠═4660c761-678b-451d-af1a-e352b939310b
# ╟─1bc42b3b-d6c3-42fc-9216-ae0263e36f42
# ╟─9d3956bf-daf8-4561-86aa-20c606c1cbd8
# ╠═dd966271-9f26-4056-a4bd-aab1a66219d6
# ╟─a90062e0-432c-4fc3-9232-95354d999068
# ╠═52d882a8-fd52-44c9-8618-d8d4cacba171
# ╟─fd963f07-d4dd-41e4-9ad0-abdef4e4cb5d
# ╠═868b57bd-1d79-4c54-8272-a4407338668e
# ╠═0d6e0006-bf1d-4ad2-82f9-6a11f616b85c
# ╟─0c8879e4-411d-4d1a-959b-f49d802d0f55
# ╠═88e2c94e-ad35-475c-949a-ce4cd30a5d57
# ╠═a150dd1f-eff1-40f6-b6a5-61accf821bdf
# ╠═854824e6-2d70-403b-88bf-f45dc7f6de46
# ╠═28b8b7e7-8d97-448d-9777-159582ccd140
# ╟─09e7f007-8d42-4e80-a5f1-c81abb652545
# ╠═d7e07781-3aac-40f0-a58f-430837d73be0
# ╟─2e1016c9-f2cf-4147-9834-b8a176d88502
# ╠═937b24e8-f716-419e-871a-81314254d702
# ╟─6d7680e3-a088-4be3-9a40-acbfbeafe41f
# ╠═e2ff8ba9-dfad-4741-8eea-ad59532c16a3
