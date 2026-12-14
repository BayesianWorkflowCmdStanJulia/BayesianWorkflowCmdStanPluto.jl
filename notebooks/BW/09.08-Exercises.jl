### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 950e31e6-834c-4aaa-8e4f-2c6f6445c246
using Pkg

# ╔═╡ 94afd37a-0716-4351-bb19-6f501cb99335
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ bda311af-09be-43d5-b581-785b2c834f54
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 4e9789c0-b81b-4646-816a-656e3bb1863a
md" ## Chapter 9.8 - Comparing and improving models: exercises."

# ╔═╡ 4f22c2bc-539e-4dbb-bdd4-c6b69912ce3a
md" ##### Set page layout for notebook."

# ╔═╡ 96fbb08f-cb41-4ea8-91a4-d83dcb5dc828
notebook_layout()

# ╔═╡ 6401e59a-9819-416b-bbf7-a01034aca656
md"""
Worked versions of exercise 9.2 (the 8 schools with school-level predictors) and exercises 9.5-9.7 (one- and two-compartment pharmacokinetic models written as ordinary differential equations in Stan). Exercise 9.1 builds on the Pew survey data of exercise 6.5, and exercises 9.3 and 9.4 need the data of Lei, Gelman and Ghitza (2017); these are not covered here. None of this is in the book's code.
"""

# ╔═╡ 85e0e08f-9f43-463d-b9ec-3b7871fddcc8
lse(x) = (m = maximum(x); m + log(sum(exp.(x .- m))));

# ╔═╡ 8bf1aaf4-e7c5-4555-9a38-0769219d9552
md" ### Exercise 9.2: the 8 schools with predictors."

# ╔═╡ f056bb9d-30bc-41d5-9217-430140324e56
md"
``\theta_j = \mu + \beta_1 \, \text{private}_j + \beta_2 \, \text{class size}_j + \tau \eta_j`` (class size standardized), with three priors on ``\beta``: noninformative (flat), weakly informative normal(0, 10), strong normal(0, 1); and the original model without predictors.
"

# ╔═╡ 72c1ca03-acbb-4d20-9ac9-358dc8a444ae
begin
	schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame)
	Xs = hcat(Float64.(schools.type .== "Private"), (schools.class_size .- mean(schools.class_size)) ./ std(schools.class_size))
	schools
end

# ╔═╡ 114ed3df-e359-4f07-b11c-2c19b5abd95d
stan_schools_reg = "
data {
  int<lower=0> J, K;
  matrix[J, K] X;
  vector[J] y;
  vector<lower=0>[J] sigma;
  real beta_sd;            // 0 for a flat prior
}
parameters {
  real mu;
  vector[K] beta;
  real<lower=0> tau;
  vector[J] eta;
}
transformed parameters {
  vector[J] theta = mu + X * beta + tau * eta;
}
model {
  if (beta_sd > 0) beta ~ normal(0, beta_sd);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
generated quantities {
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = normal_lpdf(y[j] | theta[j], sigma[j]);
}
";

# ╔═╡ cd4399aa-dc15-4116-8e6b-e1ab7361c885
begin
	m_sr = StanModel("schools_reg", stan_schools_reg)
	school_models = [("no predictors", zeros(8, 0), 0.0), ("flat prior on β", Xs, 0.0),
		("normal(0, 10) on β", Xs, 10.0), ("normal(0, 1) on β", Xs, 1.0)]
	school_fits = map(school_models) do (label, X, s)
		fit = stan(m_sr, Sample(; delta = 0.99, num_samples = 2000); seed = 1,
			data = (J = 8, K = size(X, 2), X = X, y = schools.y, sigma = schools.sigma, beta_sd = s))
		post = posterior_df(fit)
		_, loos, ks = psisloo(Matrix(select(post, r"^log_lik\.")))
		(label = label, post = post, loos = loos, ks = ks, divergent = sum(sampler_diagnostics(fit).divergent))
	end
	DataFrame([(model = f.label, beta_private = "beta.1" in names(f.post) ? mean(f.post[:, "beta.1"]) : missing,
		sd_private = "beta.1" in names(f.post) ? std(f.post[:, "beta.1"]) : missing,
		beta_class_size = "beta.2" in names(f.post) ? mean(f.post[:, "beta.2"]) : missing,
		tau_median = median(f.post.tau), theta_A = median(f.post[:, "theta.1"]), theta_G = median(f.post[:, "theta.7"]),
		divergent = f.divergent) for f in school_fits])
end

# ╔═╡ 78757367-092e-4810-865c-821bdb4fbd6a
md"
With only eight schools, the flat prior leaves the coefficients very uncertain (posterior sd about 15 for the private-school effect); normal(0, 10) still leaves them uncertain, and the strong prior pulls the coefficients to zero so that the model is nearly the original one. In all cases ``\tau`` is poorly determined. (c) The LOO comparison (with eight observations and high Pareto k values, only a rough guide):
"

# ╔═╡ 7b4dbee0-dca5-4ae2-9f1a-7e5843221254
let
	c = loo_compare([f.label => f.loos for f in school_fits]; reference = "no predictors")
	c.max_pareto_k = [maximum(f.ks) for f in school_fits]
	c
end

# ╔═╡ 650b6229-207a-4020-886e-f90bd5891790
md"
None of the expanded models predicts clearly better than the original (with the strong prior the model is nearly the original one, and so is its LOO): the data do not contain enough information to estimate how coaching effects depend on school type or class size.
"

# ╔═╡ b5b64480-4fac-471a-9991-7008a2835818
md" ### Exercises 9.5-9.7: pharmacokinetic models."

# ╔═╡ e248aae9-918b-4fd1-b580-bf7eb86068e8
md"
A dose of 1200 mg at ``t = 0`` and twelve concentration measurements. The one-compartment model:
``u_{\rm gut}' = -k_a u_{\rm gut}``, ``u_{\rm cent}' = k_a u_{\rm gut} - (CL/V_{\rm cent}) u_{\rm cent}``, concentration ``c = u_{\rm cent}/V_{\rm cent}``, ``y \sim \text{lognormal}(\log c, \sigma)``. The two-compartment model adds a peripheral compartment with intercompartmental clearance ``Q`` and volume ``V_{\rm peri}``. Both are solved with `ode_rk45` in Stan; a flag selects the model.
"

# ╔═╡ 1680d869-d0f1-4c0e-8711-1d9a9e50ed72
begin
	pk_t = [0.083, 0.167, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8]
	pk_y = [3.79, 5.80, 12.79, 15.52, 9.98, 18.65, 13.21, 13.91, 8.16, 4.81, 4.59, 2.23]
	t_grid = collect(range(0.05, 10; length = 80))
end;

# ╔═╡ 2ff47392-6c85-46c1-b0e6-8e128c307f36
stan_pk = "
functions {
  vector pk_rhs(real t, vector u, real ka, real CL, real V, real Q, real Vp, int two) {
    vector[3] du;
    du[1] = -ka * u[1];
    du[2] = ka * u[1] - CL / V * u[2];
    du[3] = 0;
    if (two) {
      du[2] += -Q / V * u[2] + Q / Vp * u[3];
      du[3] = Q / V * u[2] - Q / Vp * u[3];
    }
    return du;
  }
}
data {
  int<lower=0> N;
  array[N] real t;
  vector[N] y;
  real dose;
  int<lower=0> N_grid;
  array[N_grid] real t_grid;
  int<lower=0, upper=1> two;
}
parameters {
  real<lower=0> CL;
  real<lower=0> V;
  real<lower=0> ka;
  real<lower=0> sigma;
  array[two] real<lower=0> Q;
  array[two] real<lower=0> Vp;
}
transformed parameters {
  vector[N] conc;
  {
    real Q_ = two ? Q[1] : 1;
    real Vp_ = two ? Vp[1] : 1;
    array[N] vector[3] u = ode_rk45(pk_rhs, [dose, 0, 0]', 0, t, ka, CL, V, Q_, Vp_, two);
    for (i in 1:N) conc[i] = u[i][2] / V;
  }
}
model {
  CL ~ lognormal(log(10), 0.25);
  V ~ lognormal(log(35), 0.25);
  ka ~ lognormal(log(2.5), 1);
  sigma ~ normal(0, 1);
  Q ~ lognormal(log(15), 0.5);
  Vp ~ lognormal(log(105), 0.5);
  y ~ lognormal(log(conc), sigma);
}
generated quantities {
  vector[N_grid] conc_central;
  vector[N_grid] amount_gut;
  vector[N_grid] conc_peripheral;
  array[N] real y_rep = lognormal_rng(log(conc), sigma);
  vector[N] log_lik;
  {
    real Q_ = two ? Q[1] : 1;
    real Vp_ = two ? Vp[1] : 1;
    array[N_grid] vector[3] u = ode_rk45(pk_rhs, [dose, 0, 0]', 0, t_grid, ka, CL, V, Q_, Vp_, two);
    for (i in 1:N_grid) {
      amount_gut[i] = u[i][1];
      conc_central[i] = u[i][2] / V;
      conc_peripheral[i] = two ? u[i][3] / Vp_ : 0;
    }
  }
  for (i in 1:N) log_lik[i] = lognormal_lpdf(y[i] | log(conc[i]), sigma);
}
";

# ╔═╡ 4a437978-233f-42f7-9cb3-f189c85990c3
begin
	m_pk = StanModel("pk", stan_pk)
	pk_fits = map([0, 1]) do two
		fit = stan(m_pk, Sample(; delta = 0.95); seed = 1,
			data = (N = 12, t = pk_t, y = pk_y, dose = 1200.0, N_grid = length(t_grid), t_grid = t_grid, two = two))
		(fit = fit, post = posterior_df(fit))
	end
	vcat([let s = fit_summary(f.fit, two == 0 ? [:CL, :V, :ka, :sigma] : [:CL, :V, :ka, :sigma, :Q, :Vp])
		s.model .= two == 0 ? "one compartment" : "two compartments"
		s[:, [:model, :name, :Mean, :StdDev, Symbol("5%"), Symbol("95%"), :ESS_bulk, :R_hat]]
	end for (two, f) in zip([0, 1], pk_fits)]...)
end

# ╔═╡ ce9096f9-a447-4d7a-a13d-5a999846f04b
[sampler_diagnostics(f.fit).divergent for f in pk_fits]

# ╔═╡ 50e1fc16-5b5b-4ac7-885f-604b8386391d
md"
(b) Expected concentrations with 90% intervals, and (c) the data with 90% posterior predictive intervals:
"

# ╔═╡ 123608e1-4e6c-45e5-ae72-f5106e625a42
let
	f = Figure(; size = (1100, 750))
	band_line!(ax, M, color, label) = begin
		band!(ax, t_grid, [quantile(c, 0.05) for c in eachcol(M)], [quantile(c, 0.95) for c in eachcol(M)]; color = (color, 0.25))
		lines!(ax, t_grid, vec(median(M; dims = 1)); color, label)
	end
	for (j, (f_, title)) in enumerate(zip(pk_fits, ["One compartment", "Two compartments"]))
		p = f_.post
		ax = Axis(f[1, j]; title = title, xlabel = "Hours", ylabel = "Concentration (mg/L)")
		band_line!(ax, Matrix(select(p, r"^conc_central\.")), :blue, "central")
		j == 2 && band_line!(ax, Matrix(select(p, r"^conc_peripheral\.")), :green, "peripheral")
		scatter!(ax, pk_t, pk_y; color = :black)
		axislegend(ax)
		ax = Axis(f[2, j]; xlabel = "Hours", ylabel = "Concentration (mg/L)", title = "Posterior predictive check, log scale", yscale = log10)
		yrep = Matrix(select(p, r"^y_rep\."))
		rangebars!(ax, pk_t, [quantile(c, 0.05) for c in eachcol(yrep)], [quantile(c, 0.95) for c in eachcol(yrep)]; color = :steelblue, linewidth = 3)
		scatter!(ax, pk_t, pk_y; color = :black)
	end
	f
end

# ╔═╡ cb6bba34-7a4d-4894-96db-8894af6a1b3e
md"
In the one-compartment model the concentration can fall only along a single exponential after absorption, while the data fall quickly after the peak and then more slowly (4.6 at 6 hours, 2.2 at 8 hours); its larger ``\sigma`` (about 0.33 against 0.28) absorbs the misfit. The two-compartment model can follow both phases. Both models are converged (``\widehat{R} \approx 1``, bulk ESS above 1000, no divergences).

Exercise 9.7 (a): LOO comparison of the two models (twelve observations; check the Pareto k values):
"

# ╔═╡ efbf767f-8747-4066-b079-9ac64a8a2a8a
let
	lp = [psisloo(Matrix(select(f.post, r"^log_lik\."))) for f in pk_fits]
	c = loo_compare(["one compartment" => lp[1][2], "two compartments" => lp[2][2]]; reference = "one compartment")
	c.max_pareto_k = [maximum(l[3]) for l in lp]
	c
end

# ╔═╡ 5bae562a-b886-4ae2-9f11-0d63b9769f8a
md"
The two-compartment model is ahead by about 1.7 ± 1.7, probability about 0.84 of predicting better, with only 12 observations.

(b) The one-compartment model is the two-compartment model with a prior that puts ``Q`` at zero (or ``V_{\rm peri}`` at zero), so no drug enters the peripheral compartment. An intermediate model puts a prior on ``Q`` concentrated near zero but with a tail, letting the data decide how much of a second compartment is needed, a continuous model expansion as in Section 9.7.
"

# ╔═╡ Cell order:
# ╠═950e31e6-834c-4aaa-8e4f-2c6f6445c246
# ╠═94afd37a-0716-4351-bb19-6f501cb99335
# ╠═bda311af-09be-43d5-b581-785b2c834f54
# ╟─4e9789c0-b81b-4646-816a-656e3bb1863a
# ╟─4f22c2bc-539e-4dbb-bdd4-c6b69912ce3a
# ╠═96fbb08f-cb41-4ea8-91a4-d83dcb5dc828
# ╟─6401e59a-9819-416b-bbf7-a01034aca656
# ╠═85e0e08f-9f43-463d-b9ec-3b7871fddcc8
# ╟─8bf1aaf4-e7c5-4555-9a38-0769219d9552
# ╟─f056bb9d-30bc-41d5-9217-430140324e56
# ╠═72c1ca03-acbb-4d20-9ac9-358dc8a444ae
# ╠═114ed3df-e359-4f07-b11c-2c19b5abd95d
# ╠═cd4399aa-dc15-4116-8e6b-e1ab7361c885
# ╟─78757367-092e-4810-865c-821bdb4fbd6a
# ╠═7b4dbee0-dca5-4ae2-9f1a-7e5843221254
# ╟─650b6229-207a-4020-886e-f90bd5891790
# ╟─b5b64480-4fac-471a-9991-7008a2835818
# ╟─e248aae9-918b-4fd1-b580-bf7eb86068e8
# ╠═1680d869-d0f1-4c0e-8711-1d9a9e50ed72
# ╠═2ff47392-6c85-46c1-b0e6-8e128c307f36
# ╠═4a437978-233f-42f7-9cb3-f189c85990c3
# ╠═ce9096f9-a447-4d7a-a13d-5a999846f04b
# ╟─50e1fc16-5b5b-4ac7-885f-604b8386391d
# ╠═123608e1-4e6c-45e5-ae72-f5106e625a42
# ╟─cb6bba34-7a4d-4894-96db-8894af6a1b3e
# ╠═efbf767f-8747-4066-b079-9ac64a8a2a8a
# ╟─5bae562a-b886-4ae2-9f11-0d63b9769f8a
