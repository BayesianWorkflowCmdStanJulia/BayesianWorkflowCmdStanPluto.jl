### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ c0103c9b-be3b-4fca-90be-adcd2e25d100
using Pkg

# ╔═╡ 3640a01b-4219-449a-8a1d-4a1ecc1f2b1d
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 9beddbfd-f460-417e-b288-959b883f97b4
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 3f6e7a13-2141-4b4a-8712-a0ab9d7e404b
md" ## Chapter 22.1-22.3 - Incremental development and testing, black cat adoptions: synthetic data and censoring."

# ╔═╡ 8e088087-b1b2-484f-8b25-a22f629b3b87
md" ##### Set page layout for notebook."

# ╔═╡ 9c33e899-d351-46bd-8a7a-497cde37887e
notebook_layout()

# ╔═╡ 97fdecd5-73ef-4594-9842-bc0a453917c9
md"""
Sections 22.1-22.3 of the book (`cat_adoptions/cat_adoptions.R`): are black cats adopted more slowly than cats of other colors? 22,356 cat records from the Austin Animal Center, about half of them censored (transferred, died, still in the shelter, ...). The model is built in steps, each tested on simulated data first: a geometric waiting time model for the observed adoptions only, then with censoring.
"""

# ╔═╡ 5b9c24b4-42fd-4a9d-a92a-c96147c3c0f5
begin
	cats = CSV.read(bw_datadir("cat_adoptions", "austin_cats.csv"), DataFrame; delim = ';')
	cats_data = (N = nrow(cats), days = cats.days_to_event, adopted = Int.(cats.out_event .== "Adoption"),
		color = ifelse.(cats.color .== "Black", 1, 2))
	(cats = nrow(cats), adopted = sum(cats_data.adopted), censored = sum(1 .- cats_data.adopted), black = sum(cats_data.color .== 1))
end

# ╔═╡ a56ca8c9-bee7-4901-b30c-83d23776eb00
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

# ╔═╡ a477639f-6769-4404-a8b7-7bb35efa6943
md" #### 100 random cats: days observed, adopted (dot) or censored; black cats in black, other colors in orange."

# ╔═╡ eadb7ec0-133c-4e06-a985-22c15e01988f
let rng = Xoshiro(1)
	idx = sample(rng, 1:cats_data.N, 100; replace = false)
	f = Figure(; size = (800, 600))
	ax = Axis(f[1, 1]; xlabel = "Days observed", ylabel = "Cat")
	for (i, j) in enumerate(idx)
		color = cats_data.color[j] == 1 ? :black : :orange
		lines!(ax, [0, cats_data.days[j]], [i, i]; color, linewidth = 3)
		cats_data.adopted[j] == 1 && scatter!(ax, [cats_data.days[j]], [i]; color, markersize = 9)
	end
	f
end

# ╔═╡ 5d15a5b4-10fd-4cc8-a4a4-5955e0fa3356
md"
### Synthetic cat adoptions

With a constant daily probability ``p_k`` of adoption for color ``k``, the waiting time ``d`` is geometric:

```math
p(d \mid p_k) = p_k (1 - p_k)^{d - 1}.
```

`sim_cats` above simulates this (the book's `cat_adopt` and `sim_cats1`); without a censoring time all cats are eventually adopted.
"

# ╔═╡ c8072a7f-8b82-4489-aa08-3ae77a94fd73
sim_cats(10, [0.1, 0.2]; rng = Xoshiro(2))

# ╔═╡ 93c0c382-5fad-409c-b887-cc2c68df7ed6
md"
### Model 1: observed adoptions only

The censored cats are ignored for now (the `else` branch is empty).
"

# ╔═╡ c3939aab-6434-4c2d-878e-f4c728f2277e
stan_observed = "
// observed adoptions only
data{
  int N;
  array[N] int adopted; // 1/0 indicator
  array[N] int days;       // days until event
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
      // something here
    }
  }
}
";

# ╔═╡ 2620b939-9553-40ec-9614-5e8f3d4ab153
md" #### Figure 22.1: prior predictive distribution, survival curves of 1000 simulated cats for 12 draws of ``p \sim \text{beta}(1, 10)``."

# ╔═╡ 5cb156b4-9787-4995-bbfd-6bbe709f2aae
let rng = Xoshiro(3)
	f = Figure(; size = (600, 450))
	ax = survival_axis(f[1, 1], "Prior predictive distribution")
	for _ in 1:12
		km_curves!(ax, sim_cats(1000, rand(rng, Beta(1, 10), 2); rng))
	end
	f
end

# ╔═╡ df42638d-0162-4a42-9d12-df2e4d18ac50
md"
These priors are not informative: they allow very slow and very fast adoption, and very small or very large differences between the colors.

#### Test on 1000 simulated cats with ``p = (0.10, 0.15)``
"

# ╔═╡ f05878d2-5978-4262-be2a-6200ca81ea2d
begin
	m_observed = StanModel("adoptions_observed", stan_observed)
	sim1 = sim_cats(1000, [0.10, 0.15]; rng = Xoshiro(4))
	p_summary(stan(m_observed, Sample(); data = sim1, seed = 123))
end

# ╔═╡ 00cce12b-3a0f-4ef1-9da9-3e34c3d23e39
md" The posterior recovers the simulated probabilities (book: 0.10 and 0.16). Now the real cats:"

# ╔═╡ 27ad3f13-775d-4e2f-a013-989657ee9e1f
begin
	fit1 = stan(m_observed, Sample(); data = cats_data, seed = 123)
	post1 = posterior_df(fit1)
	p_summary(fit1)
end

# ╔═╡ 4c8b8cc8-10ba-4e99-961d-2769d376afa1
md" #### Figure 22.2: posterior predictive survival curves of model 1 for 12 posterior draws, for 1000 and for 100 cats."

# ╔═╡ 3f8b6d34-3e69-4622-a43d-cbb29bee6e61
let rng = Xoshiro(5)
	f = Figure(; size = (1000, 430))
	for (c, n) in enumerate((1000, 100))
		ax = survival_axis(f[1, c], "Posterior predictive distribution ($n cats)")
		for s in 1:12
			km_curves!(ax, sim_cats(n, [post1[s, "p.1"], post1[s, "p.2"]]; rng))
		end
	end
	f
end

# ╔═╡ 072533d3-8658-4331-8ef1-8c6632d939b1
md"
Black cats (``p_1 \approx 0.02``, book 0.02) seem to have a lower daily probability of adoption than other cats (``p_2 \approx 0.03``). With 1000 cats the difference is clear; with 100 cats the process variation dominates. But the model ignores the censored cats.

### Model 2: with censoring

A cat of color ``k`` is still not adopted after ``d`` days with probability ``(1 - p_k)^d``, and this is the contribution of a censored cat. The simulation censors all cats not adopted before day 50.
"

# ╔═╡ c8aabdf1-7ae0-4b4e-ad18-51c1d1937ae9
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

# ╔═╡ a375c628-a18d-4de4-85e4-dee06a9a845d
begin
	m_censored = StanModel("adoptions_censored", stan_censored)
	sim2 = sim_cats(1000, [0.01, 0.02]; cens = 50, rng = Xoshiro(6))
	fit2s = stan(m_censored, Sample(); data = sim2, seed = 123)
	fit1s = stan(m_observed, Sample(); data = sim2, seed = 123)
	(censored = sum(1 .- sim2.adopted),
	 model_2 = p_summary(fit2s), model_1 = p_summary(fit1s),
	 expected_wait_model_2 = round.(mean(1 ./ Matrix(posterior_df(fit2s)[:, ["p.1", "p.2"]]); dims = 1); digits = 1),
	 expected_wait_model_1 = round.(mean(1 ./ Matrix(posterior_df(fit1s)[:, ["p.1", "p.2"]]); dims = 1); digits = 1))
end

# ╔═╡ ceca6e14-c914-40a1-b6ec-1c6cf40b4784
md"
The censoring model recovers ``p = (0.01, 0.02)``, expected waiting times of 100 and 50 days. Ignoring censoring exaggerates the adoption rates (book: 0.04 and 0.05, about 25 and 20 days).

Now the real cats:
"

# ╔═╡ 070c2b6a-d2fb-44d2-a5c7-f4c2359c5da7
begin
	fit2 = stan(m_censored, Sample(); data = cats_data, seed = 123)
	post2 = posterior_df(fit2)
	(model_2 = p_summary(fit2),
	 expected_wait = (black = mean(1 ./ post2[:, "p.1"]), other = mean(1 ./ post2[:, "p.2"])),
	 P_black_slower = mean(post2[:, "p.1"] .< post2[:, "p.2"]))
end

# ╔═╡ 53a24ad2-bb3d-4e2d-8567-082ccfe7c995
md" #### Figure 22.3: posterior predictive survival curves of the censoring model (thin, 12 draws, 1000 cats), and one simulation of 10,000 cats from model 1 (thick)."

# ╔═╡ 211a40d3-0287-4b24-9197-60162579b15d
let rng = Xoshiro(7)
	f = Figure(; size = (600, 450))
	ax = survival_axis(f[1, 1], "Posterior predictive distribution (1000 cats)")
	for s in 1:12
		km_curves!(ax, sim_cats(1000, [post2[s, "p.1"], post2[s, "p.2"]]; rng))
	end
	km_curves!(ax, sim_cats(10_000, [post1[1, "p.1"], post1[1, "p.2"]]; rng); linewidth = 4)
	f
end

# ╔═╡ a89e4e0e-22f3-47e6-8905-b17a687bc1ad
md"
The curves of the censoring model decay more slowly: model 1 overestimates the adoption rates.

#### Addition: the Kaplan-Meier curves of the real data (thick) with the posterior predictive curves of model 2

The real data have censoring at many different times, so the replicated data are compared with the data through the estimated survival curves, which account for censoring (the comparison the end of `cat_adoptions.R` sketches).
"

# ╔═╡ 9b0eb6ac-6601-4492-a3d6-ee60db15b091
let rng = Xoshiro(8)
	f = Figure(; size = (700, 450))
	ax = survival_axis(f[1, 1], "Real cats (Kaplan-Meier) and model 2"; xmax = 150)
	for s in 1:12
		km_curves!(ax, sim_cats(1000, [post2[s, "p.1"], post2[s, "p.2"]]; rng); alpha = 0.3, linewidth = 1)
	end
	km_curves!(ax, cats_data; alpha = 1, linewidth = 3)
	f
end

# ╔═╡ 63ef4390-9cb4-4673-aed2-2aae1dd58c45
md"
The constant daily adoption probability does not describe the real waiting times well: many cats are adopted in the first weeks, and the cats that wait long have a much smaller daily probability. As the book says in Section 22.5, a realistic analysis would let the probability change over time and depend on variables such as age.
"

# ╔═╡ Cell order:
# ╠═c0103c9b-be3b-4fca-90be-adcd2e25d100
# ╠═3640a01b-4219-449a-8a1d-4a1ecc1f2b1d
# ╠═9beddbfd-f460-417e-b288-959b883f97b4
# ╟─3f6e7a13-2141-4b4a-8712-a0ab9d7e404b
# ╟─8e088087-b1b2-484f-8b25-a22f629b3b87
# ╠═9c33e899-d351-46bd-8a7a-497cde37887e
# ╟─97fdecd5-73ef-4594-9842-bc0a453917c9
# ╠═5b9c24b4-42fd-4a9d-a92a-c96147c3c0f5
# ╠═a56ca8c9-bee7-4901-b30c-83d23776eb00
# ╟─a477639f-6769-4404-a8b7-7bb35efa6943
# ╠═eadb7ec0-133c-4e06-a985-22c15e01988f
# ╟─5d15a5b4-10fd-4cc8-a4a4-5955e0fa3356
# ╠═c8072a7f-8b82-4489-aa08-3ae77a94fd73
# ╟─93c0c382-5fad-409c-b887-cc2c68df7ed6
# ╠═c3939aab-6434-4c2d-878e-f4c728f2277e
# ╟─2620b939-9553-40ec-9614-5e8f3d4ab153
# ╠═5cb156b4-9787-4995-bbfd-6bbe709f2aae
# ╟─df42638d-0162-4a42-9d12-df2e4d18ac50
# ╠═f05878d2-5978-4262-be2a-6200ca81ea2d
# ╟─00cce12b-3a0f-4ef1-9da9-3e34c3d23e39
# ╠═27ad3f13-775d-4e2f-a013-989657ee9e1f
# ╟─4c8b8cc8-10ba-4e99-961d-2769d376afa1
# ╠═3f8b6d34-3e69-4622-a43d-cbb29bee6e61
# ╟─072533d3-8658-4331-8ef1-8c6632d939b1
# ╠═c8aabdf1-7ae0-4b4e-ad18-51c1d1937ae9
# ╠═a375c628-a18d-4de4-85e4-dee06a9a845d
# ╟─ceca6e14-c914-40a1-b6ec-1c6cf40b4784
# ╠═070c2b6a-d2fb-44d2-a5c7-f4c2359c5da7
# ╟─53a24ad2-bb3d-4e2d-8567-082ccfe7c995
# ╠═211a40d3-0287-4b24-9197-60162579b15d
# ╟─a89e4e0e-22f3-47e6-8905-b17a687bc1ad
# ╠═9b0eb6ac-6601-4492-a3d6-ee60db15b091
# ╟─63ef4390-9cb4-4673-aed2-2aae1dd58c45
