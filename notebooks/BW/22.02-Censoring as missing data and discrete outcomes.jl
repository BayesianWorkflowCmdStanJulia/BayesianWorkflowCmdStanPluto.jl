### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 9238a2e0-1352-45f8-b386-a40ee93dcdaa
using Pkg

# ╔═╡ b12b71e2-5129-464a-9bbc-69f59a3dae76
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ c4f354d7-2258-4fe6-8dc3-33fb5476f54d
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 506e06b3-210e-46cf-be54-fe12d7c119e1
md" ## Chapter 22.3-22.4 - Incremental development and testing, black cat adoptions: censoring as missing data and discrete outcomes."

# ╔═╡ e91aef13-a16c-4e53-9b0e-fff989378306
md" ##### Set page layout for notebook."

# ╔═╡ 78dc7c5c-5085-4b4e-9fa1-49608c67ac61
notebook_layout()

# ╔═╡ c7b868d0-e716-4c2b-ab50-e29ced91295e
md"""
Sections 22.3 (second part) and 22.4 of the book: two other ways to handle the censored cats, imputing the unknown adoption times as parameters, and modeling the event (adoption or censoring) as a Poisson count with the waiting time as exposure. All should give the same inference as the censoring model of notebook 22.01.
"""

# ╔═╡ 22f30507-6f34-4791-812f-2733618995cd
begin
	cats = CSV.read(bw_datadir("cat_adoptions", "austin_cats.csv"), DataFrame; delim = ';')
	cats_data = (N = nrow(cats), days = cats.days_to_event, adopted = Int.(cats.out_event .== "Adoption"),
		color = ifelse.(cats.color .== "Black", 1, 2))
	(cats = nrow(cats), adopted = sum(cats_data.adopted), censored = sum(1 .- cats_data.adopted), black = sum(cats_data.color .== 1))
end

# ╔═╡ 33382a57-50da-4fa5-ba88-bc395ee19de1
begin
	# simulate n cats with a constant daily adoption probability p[color]; cats still waiting at day cens are censored
	function sim_cats(n, p; cens = Inf, rng = Random.default_rng())
		color = rand(rng, 1:2, n)
		days = [rand(rng, Geometric(p[c])) + 1 for c in color]
		adopted = Int.(days .< cens)
		(N = n, days = Int.(min.(days, cens)), color = color, adopted = adopted)
	end
	# Kaplan-Meier estimate of the proportion not yet adopted
	function km(days, adopted)
		ts = sort(unique(days))
		S = Float64[1.0]
		for t in ts
			at_risk = count(>=(t), days)
			events = count(i -> days[i] == t && adopted[i] == 1, eachindex(days))
			push!(S, S[end] * (1 - events / at_risk))
		end
		[0; ts], S
	end
	# survival curves of both colors (black and orange) of one dataset
	function km_curves!(ax, d; alpha = 0.5, linewidth = 2)
		for (c, color) in ((1, :black), (2, :orange))
			ts, S = km(d.days[d.color .== c], d.adopted[d.color .== c])
			stairs!(ax, ts, S; step = :post, color = (color, alpha), linewidth)
		end
		ax
	end
	survival_axis(f, title; xmax = 50) = Axis(f; title, xlabel = "days", ylabel = "proportion un-adopted", limits = ((0, xmax), (0, 1)))
	p_summary(fit, vars = ["p[1]", "p[2]"]) = filter(r -> r.name in vars, fit_summary(fit))[:, [:name, :Mean, :StdDev, :R_hat, :ESS_bulk]]
end;

# ╔═╡ 5dacfebb-951f-4a42-bf3c-fdd31c8e545f
stan_censored = "
// all events, including censored
data{
  int N;
  array[N] int adopted; // 1/0 indicator
  array[N] int days;    // days until event
  array[N] int color;   // 1=black, 2=other
}
parameters{
  vector<lower=0,upper=1>[2] p;
}
model{
  p ~ beta(1,10);
  for (i in 1:N) {
    real P = p[color[i]];
    if (adopted[i]==1) {
      target += log((1-P)^(days[i]-1) * P);
    } else {
      target += log((1-P)^days[i]);
    }
  }
}
";

# ╔═╡ e61ed61b-c970-48b7-985f-42c1ef5d64b0
begin
	m_censored = StanModel("adoptions_censored", stan_censored)
	sim2 = sim_cats(1000, [0.01, 0.02]; cens = 50, rng = Xoshiro(6))
	fit2s = stan(m_censored, Sample(); data = sim2, seed = 123)
	fit2 = stan(m_censored, Sample(); data = cats_data, seed = 123)
end;

# ╔═╡ fe19c4ec-1104-41c3-9b22-c0dc4766a73b
md"
### Censoring as missing data

Each unknown adoption time is a parameter with the censoring time as lower bound, and has the same geometric density as the observed times (here continuous). The book's first version declares a parameter for every cat and pins those of the adopted cats to the observed days with a `normal(days[i], 0.01)`:
"

# ╔═╡ 0c5fd19e-44d4-48e9-b1ee-fc11771138fc
stan_imputation = "
// imputation version
data{
  int N;
  array[N] int adopted; // 1/0 indicator
  vector[N] days;    // days until event
  array[N] int color;   // 1=black, 2=other
}
parameters{
  vector<lower=0,upper=1>[2] p;
  vector<lower=days>[N] days_imputed;
}
model{
  p ~ beta(1,10);
  for (i in 1:N) {
    real P = p[color[i]];
    if (adopted[i]==1) {
      target += log((1-P)^(days[i]-1) * P);
      days_imputed[i] ~ normal(days[i],0.01);
    } else {
      target += log((1-P)^(days_imputed[i]-1) * P);
    }
  }
}
";

# ╔═╡ 591d2331-e4a4-47a6-af64-d8651abe0f7d
begin
	m_imputation = StanModel("adoptions_imputation", stan_imputation)
	t_imp = @elapsed fit3s = stan(m_imputation, Sample(); data = sim2, seed = 123)
	(seconds = round(t_imp; digits = 1), summary = p_summary(fit3s))
end

# ╔═╡ 99ecb173-067a-45c8-8ef4-44ad205f596e
md"
The second version has parameters only for the censored cats, indexed by `censored`:
"

# ╔═╡ 65b53106-7213-4d15-9c3d-ef0200081da2
stan_imputation2 = "
// imputation version with fewer parameters
data {
  int N;
  int N_censored;
  array[N_censored] int censored; // locations of censored observations
  array[N] int adopted;           // 1/0 indicator
  vector[N] days;                 // days until event
  array[N] int color;             // 1=black, 2=other
}
parameters {
  vector<lower=0,upper=1>[2] p;
  vector<lower=days[censored]>[N_censored] days_imputed;
}
model {
  p ~ beta(1,10);
  for (i in 1:N) {
    real P = p[color[i]];
    if (adopted[i]==1) {
      target += log((1-P)^(days[i]-1) * P);
    }
  }
  // censored values now in separate loop
  for (i in 1:N_censored) {
    real P = p[color[censored[i]]];
    target += log((1-P)^(days_imputed[i]-1) * P);
  }
}
";

# ╔═╡ 0d11a654-7e1a-4b04-9a0a-5141116c5616
begin
	m_imputation2 = StanModel("adoptions_imputation2", stan_imputation2)
	with_censored(d) = merge(d, (N_censored = sum(1 .- d.adopted), censored = findall(==(0), d.adopted)))
	t_imp2 = @elapsed fit3bs = stan(m_imputation2, Sample(); data = with_censored(sim2), seed = 123)
	(seconds = round(t_imp2; digits = 1), summary = p_summary(fit3bs))
end

# ╔═╡ a9146f16-efeb-437d-9bad-f6ac549001da
md"
Both recover ``p = (0.01, 0.02)``. With the real data, 11,005 imputed waiting times:
"

# ╔═╡ 7ef6de92-97ff-41d5-9bfc-588af9e5fe90
begin
	t_imp_real = @elapsed fit3b = stan(m_imputation2, Sample(); data = with_censored(cats_data), seed = 123)
	(seconds = round(t_imp_real; digits = 1), summary = p_summary(fit3b))
end

# ╔═╡ 52e35f18-7ec4-44ff-9944-d95d3628ac69
md"
Same inference as the marginalized censoring model, but with 11,005 extra parameters the sampling takes minutes instead of seconds (`seconds` above).
"

# ╔═╡ f14fdfe6-3885-41ae-8526-631d7b7f7086
md"
### Discrete outcomes instead of durations

The event (1 for an adoption, 0 for censoring) is the number of adoptions observed in ``d_i`` days, with a constant rate ``\lambda``:

```math
y_i \sim \text{Poisson}(\lambda_{k[i]} d_i).
```
"

# ╔═╡ b9050d4f-21da-4fd3-8ef9-fd5762c5e58e
stan_poisson = "
// poisson version
data{
  int N;
  array[N] int adopted; // 1/0 indicator
  vector[N] days;    // days until event
  array[N] int color;   // 1=black, 2=other
}
parameters{
  vector<lower=0>[2] lambda;
}
model{
  lambda ~ exponential(10.0);
  adopted ~ poisson(lambda[color] .* days);
}
";

# ╔═╡ d1332843-eecb-4c83-b7b0-106c4bcffdba
begin
	m_poisson = StanModel("adoptions_poisson", stan_poisson)
	fit4s = stan(m_poisson, Sample(); data = sim2, seed = 123)
	fit4 = stan(m_poisson, Sample(); data = cats_data, seed = 123)
	(simulated = p_summary(fit4s, ["lambda[1]", "lambda[2]"]), real = p_summary(fit4, ["lambda[1]", "lambda[2]"]))
end

# ╔═╡ 36ed45f5-2104-449f-bf7d-21bf7452b8fa
md"
### All versions side by side

The posterior means of the daily adoption probabilities (for the Poisson model the rate ``\lambda``, which for small rates is close to the geometric ``p``):
"

# ╔═╡ 90fa00f9-deca-41a0-a68d-a787dbfd6595
let
	m(fit, v) = mean(posterior_df(fit)[:, v])
	DataFrame(model = ["censored (marginalized)", "imputation, all cats", "imputation, censored cats only", "Poisson"],
		sim_black = [m(fit2s, "p.1"), m(fit3s, "p.1"), m(fit3bs, "p.1"), m(fit4s, "lambda.1")],
		sim_other = [m(fit2s, "p.2"), m(fit3s, "p.2"), m(fit3bs, "p.2"), m(fit4s, "lambda.2")],
		real_black = [m(fit2, "p.1"), missing, m(fit3b, "p.1"), m(fit4, "lambda.1")],
		real_other = [m(fit2, "p.2"), missing, m(fit3b, "p.2"), m(fit4, "lambda.2")])
end

# ╔═╡ c111e9f7-bc67-4fdd-8550-41cf30aea82e
md"
The three ways of handling censoring give the same inference. The geometric probability ``p`` and the exponential rate ``\lambda`` are related by ``1 - p = e^{-\lambda}``, so ``\lambda`` is slightly larger than ``p``; the imputation version uses a continuous waiting time, whose tail integral is close to but not exactly the geometric ``(1 - p)^d``.
"

# ╔═╡ Cell order:
# ╠═9238a2e0-1352-45f8-b386-a40ee93dcdaa
# ╠═b12b71e2-5129-464a-9bbc-69f59a3dae76
# ╠═c4f354d7-2258-4fe6-8dc3-33fb5476f54d
# ╟─506e06b3-210e-46cf-be54-fe12d7c119e1
# ╟─e91aef13-a16c-4e53-9b0e-fff989378306
# ╠═78dc7c5c-5085-4b4e-9fa1-49608c67ac61
# ╟─c7b868d0-e716-4c2b-ab50-e29ced91295e
# ╠═22f30507-6f34-4791-812f-2733618995cd
# ╠═33382a57-50da-4fa5-ba88-bc395ee19de1
# ╠═5dacfebb-951f-4a42-bf3c-fdd31c8e545f
# ╠═e61ed61b-c970-48b7-985f-42c1ef5d64b0
# ╟─fe19c4ec-1104-41c3-9b22-c0dc4766a73b
# ╠═0c5fd19e-44d4-48e9-b1ee-fc11771138fc
# ╠═591d2331-e4a4-47a6-af64-d8651abe0f7d
# ╟─99ecb173-067a-45c8-8ef4-44ad205f596e
# ╠═65b53106-7213-4d15-9c3d-ef0200081da2
# ╠═0d11a654-7e1a-4b04-9a0a-5141116c5616
# ╟─a9146f16-efeb-437d-9bad-f6ac549001da
# ╠═7ef6de92-97ff-41d5-9bfc-588af9e5fe90
# ╟─52e35f18-7ec4-44ff-9944-d95d3628ac69
# ╟─f14fdfe6-3885-41ae-8526-631d7b7f7086
# ╠═b9050d4f-21da-4fd3-8ef9-fd5762c5e58e
# ╠═d1332843-eecb-4c83-b7b0-106c4bcffdba
# ╟─36ed45f5-2104-449f-bf7d-21bf7452b8fa
# ╠═90fa00f9-deca-41a0-a68d-a787dbfd6595
# ╟─c111e9f7-bc67-4fdd-8550-41cf30aea82e
