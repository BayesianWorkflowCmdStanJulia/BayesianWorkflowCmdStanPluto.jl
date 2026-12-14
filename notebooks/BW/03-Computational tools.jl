### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 861051c1-a048-4c3e-b39e-81e0761795fa
using Pkg

# ╔═╡ 96370e24-4938-4527-a76d-f85868e11431
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 321eecf9-c7b3-4ae6-b5db-ce3cb8c54381
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ fc7e5d4e-1a2d-44c7-ba9c-21f933de6711
md" ## Chapter 3 - Computational tools."

# ╔═╡ 5244fc8a-0a87-4b4e-ba2b-1cea3e57d1cc
md" ##### Set page layout for notebook."

# ╔═╡ 836a2e03-0475-432c-bf68-dd35cf085efc
notebook_layout()

# ╔═╡ b8863ff7-9fb4-4b80-8185-e8550c9c6b81
md"
Sections 3.1 to 3.4 describe statistical programming environments, probabilistic programming and notation. Here they are Julia, Stan through CmdStan.jl, and Pluto notebooks. This notebook follows Section 3.5, *A simple example of probabilistic programming*: the bioassay case study of the book (`bioassay/bioassay.R`, `bioassay0.stan` and `bioassay1.stan`), then exercises 3.1, 3.2 and 3.4.
"

# ╔═╡ 3f891d8f-1b09-4317-9a53-be6d1136c1bb
md" ### 3.5 A simple example of probabilistic programming."

# ╔═╡ afa19b56-e5b8-467f-8530-482c3687e58d
md"
An experiment on 20 rats: five rats at each of four doses of a toxin (Racine-Poon et al. 1986, also in Section 2.8 of *Bayesian Data Analysis*). The model is a logistic regression for the probability of death,

``y_j \sim \text{binomial}(n_j, \text{logit}^{-1}(a + b x_j)), \quad j = 1, \ldots, 4.``
"

# ╔═╡ d212a690-b320-4a3c-8269-24c340bfe943
bioassay = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)

# ╔═╡ ead6234d-ba20-4082-ba03-ac88e6436ff0
bioassay_data = (J = nrow(bioassay), x = bioassay.dose, N = bioassay.batch_size, y = bioassay.deaths);

# ╔═╡ 48d30ac8-db4c-4dc4-b1c8-ba2bed275b4c
let
	f = Figure(; size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "Dose log(g/ml)", ylabel = "# of deaths")
	scatter!(ax, bioassay.dose, bioassay.deaths; color = :black, markersize = 14)
	f
end

# ╔═╡ c4622309-4b40-48ff-b286-571ff20f1e2c
md" #### A first Stan program, without priors."

# ╔═╡ 080309d6-5148-4520-aaa5-790b67304b5d
stan_bioassay0 = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0, upper=N> y;
}
parameters {
  real a;
  real b;
}
model {
  y ~ binomial_logit(N, a + b * x);
}
";

# ╔═╡ 13837488-b537-4149-8248-4587541b8323
md"
The bounds on the data document and check the inputs: Stan stops with an error if a count of deaths is negative or larger than the number of rats. `binomial_logit` combines the distribution and the inverse logit link in a numerically more stable computation.

The book compiles every model in *pedantic mode*, which catches common oversights. CmdStan.jl does not show stanc's warnings; `stanc_warnings` does:
"

# ╔═╡ fdd75e73-9205-46ff-a699-8682e9af70f7
Base.Text(stanc_warnings(stan_bioassay0))

# ╔═╡ 4a78078b-5989-4a8f-975e-781db12a0e14
md"
No prior means a uniform, improper prior on ``(a, b)``. With these data the posterior is proper, and we can sample from it:
"

# ╔═╡ dff5f8dd-b9ff-42a0-a8f8-c5f8c08ce2b0
begin
	m_bioassay0 = StanModel("bioassay0", stan_bioassay0)
	fit0 = stan(m_bioassay0, Sample(); data = bioassay_data, seed = 1)
	fit_summary(fit0, [:a, :b])
end

# ╔═╡ c9448f84-efc1-4ed1-bed9-745d32d6d442
md" #### Adding prior information."

# ╔═╡ 59c5695d-a06f-4f72-bf66-306cde08901a
md"
``x`` is the log dose, so a slope ``b`` shifts the log odds of death by ``b`` when the dose is multiplied by ``e \approx 2.7``. What do slopes of 1 and 10 mean on the probability scale? And how extreme is a value of ``\pm 10`` for the intercept, the log odds of death at ``x = 0`` (1 g/ml, near the middle of the data)?
"

# ╔═╡ 1027bac2-8fc9-404b-ac20-5343e69ca7d9
DataFrame(
	quantity = ["b = 1: Pr(death) from logit⁻¹(-0.5) to logit⁻¹(0.5)",
		"b = 10: Pr(death) from logit⁻¹(-5) to logit⁻¹(5)",
		"a = ±10: Pr(death) at x = 0"],
	from = [logistic(-0.5), logistic(-5), logistic(-10)],
	to = [logistic(0.5), logistic(5), logistic(10)])

# ╔═╡ 02f5b66b-e9db-4584-b350-704d1867341a
md"
A slope of 1 is plausible for a toxin; a slope of 10 is at the edge of plausibility. So the book uses ``a, b \sim \text{normal}(0, 5)``, a soft constraint keeping ``|b|`` mostly below 10, and constrains ``b`` to be positive, as the probability of death should increase with the dose of a toxin. That also makes the LD50 below well defined.
"

# ╔═╡ d2d20098-6847-4efd-81a1-8a8dc7f906ea
stan_bioassay1 = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0, upper=N> y;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  {a, b} ~ normal(0, 5);
  y ~ binomial_logit(N, a + b * x);
}
";

# ╔═╡ 4776b7e3-5b0c-4130-b510-ff2b2c8ec362
Base.Text(isempty(stanc_warnings(stan_bioassay1)) ? "No pedantic warnings." : stanc_warnings(stan_bioassay1))

# ╔═╡ 4d472f8b-f706-4602-b1f7-0aa49ff77cf4
md" #### Printing and graphing the fitted model."

# ╔═╡ 2bcd7b2e-4187-4907-bcd3-2c9e023501a7
begin
	m_bioassay1 = StanModel("bioassay1", stan_bioassay1)
	fit1 = stan(m_bioassay1, Sample(); data = bioassay_data, seed = 1)
	fit_summary(fit1, [:lp__, :a, :b])
end

# ╔═╡ befcb959-d9d1-43fa-ada0-8d08c815d4c1
md"
The book's summary is ``a``: mean 0.64, sd 0.76, and ``b``: mean 6.50, sd 2.52. The values differ a little from run to run. Before using the draws, check that the sampler explored the posterior well: ``\widehat{R}`` (`R_hat`) below 1.01 and bulk and tail effective sample sizes (`ESS_bulk`, `ESS_tail`) above 400, and no divergent transitions:
"

# ╔═╡ d7405276-8e48-47f3-853b-9aeb974e897f
sampler_diagnostics(fit1)

# ╔═╡ 807f0c0d-9126-4743-9a7f-9372eb3e7ff1
post1 = posterior_df(fit1);

# ╔═╡ 7ca65d71-a010-4512-896e-8c197a6969de
md" #### Figure 3.1: the data, 20 posterior draws of the curve and the curve at the posterior mean."

# ╔═╡ a4c42e67-f326-4f32-9fdf-7b4e3c19d506
let
	xs = range(-1, 1; length = 100)
	f = Figure(; size = (700, 450))
	ax = Axis(f[1, 1]; xlabel = "Dose log(g/ml)", ylabel = "Pr(death)")
	Random.seed!(1)
	for s in rand(1:nrow(post1), 20)
		lines!(ax, xs, logistic.(post1.a[s] .+ post1.b[s] .* xs); color = (:red, 0.5), linewidth = 1)
	end
	lines!(ax, xs, logistic.(mean(post1.a) .+ mean(post1.b) .* xs); color = :blue, linewidth = 3)
	scatter!(ax, bioassay.dose, bioassay.deaths ./ bioassay.batch_size; color = :black, markersize = 14)
	f
end

# ╔═╡ c0d9be8f-69c4-47ce-92e1-a45277fb243d
md" #### Derived quantities: the LD50."

# ╔═╡ 4451a7b1-549e-4018-962a-64c6f34e02ab
md"
The lethal dose 50% (LD50) is the dose with a probability of death of 0.5: ``\text{logit}^{-1}(a + b x) = 0.5`` gives ``x_\text{LD50} = -a/b``. Posterior draws of any function of the parameters come from applying the function to the draws.
"

# ╔═╡ 2cd67427-c1f5-495b-b8f1-c04b6c3d9e11
begin
	post1.LD50_log_g_ml = -post1.a ./ post1.b
	post1.LD50_mg_ml = 1000 .* exp.(post1.LD50_log_g_ml)
	model_summary(post1, [:LD50_log_g_ml, :LD50_mg_ml])
end

# ╔═╡ 2ab74028-3590-43f3-baa0-d7a45709f4be
md"
The book reports a mean of -0.083 and a 90% interval of (-0.277, 0.146) for the LD50 on the log scale.

The 1983 Swiss poison regulation puts substances in hazard categories by their LD50 in mg/ml: category 3 below 500, category 4 from 500 to 2000, category 5 above 2000.
"

# ╔═╡ f0481c7e-4566-487e-9fab-1557bc130e81
(pr_category_3 = mean(post1.LD50_mg_ml .< 500),
 pr_category_4 = mean(500 .<= post1.LD50_mg_ml .< 2000),
 pr_category_5 = mean(post1.LD50_mg_ml .>= 2000))

# ╔═╡ 07c19d5d-9e39-4771-9ab4-322ba7cc09fe
md" #### Figure 3.2: quantile dot plot of the LD50 with the category boundaries."

# ╔═╡ de085b26-a0f7-4006-bbe9-493518d158b4
md"
A quantile dot plot shows 100 quantiles of the posterior as dots, stacked in bins; each dot is a 1% chance.
"

# ╔═╡ aa1c1b95-4ced-45b4-9e9b-283d8a1b0e34
let
	q = log10.(quantile(post1.LD50_mg_ml, ((1:100) .- 0.5) ./ 100))
	width = 0.012                                  # bin width in log10 units
	bins = round.(Int, q ./ width)
	xs, ys = Float64[], Float64[]
	for b in unique(bins)
		k = count(==(b), bins)
		append!(xs, fill(b * width, k)); append!(ys, 1:k)
	end
	f = Figure(; size = (900, 350))
	ax = Axis(f[1, 1]; xlabel = "LD50 mg/ml", xticks = (log10.([500, 1000, 2000]), ["500", "1000", "2000"]))
	hideydecorations!(ax); hidespines!(ax, :l, :r, :t)
	xlims!(ax, log10(375), log10(2700)); ylims!(ax, 0, maximum(ys) + 3)
	vlines!(ax, log10.([500, 2000]); color = (:black, 0.2))
	scatter!(ax, xs, ys; color = :grey30, markersize = 9)
	for (x, label) in [(log10(500) - 0.02, "Category 3"), (log10(1000), "Category 4"), (log10(2000) + 0.02, "Category 5")]
		text!(ax, x, maximum(ys) + 1.5; text = label, align = (x < log10(500) ? :right : x > log10(2000) ? :left : :center, :center))
	end
	f
end

# ╔═╡ 549a9ce1-0b6c-488d-b5e7-647103822299
md"
We can be confident that the toxin belongs to category 4, so no further experiments are needed for its classification.
"

# ╔═╡ 5cb74fca-eb21-407f-ace0-b4667c32b267
md" #### A centered predictor, as brms does."

# ╔═╡ 7a464396-2d11-4372-88d9-2652851c0c01
md"
The book also fits the model with brms, which centers the predictors and puts the prior on the intercept at the average dose. This removes the posterior correlation between intercept and slope, which makes sampling more efficient. In Stan the same model is:
"

# ╔═╡ 68e67900-186b-4a54-bf9f-e4327a55dd3b
stan_bioassay1c = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0, upper=N> y;
}
transformed data {
  real x_mean = mean(x);
  vector[J] x_c = x - x_mean;
}
parameters {
  real a_c;
  real<lower=0> b;
}
model {
  a_c ~ normal(0, 5);
  b ~ normal(0, 5);
  y ~ binomial_logit(N, a_c + b * x_c);
}
generated quantities {
  real a = a_c - b * x_mean;
}
";

# ╔═╡ ab01ab4b-00fc-4530-8d13-e8734ee8f789
begin
	m_bioassay1c = StanModel("bioassay1c", stan_bioassay1c)
	fit1c = stan(m_bioassay1c, Sample(); data = bioassay_data, seed = 1)
	fit_summary(fit1c, [:a_c, :a, :b])
end

# ╔═╡ 6cec8474-a930-4627-b6e6-a0da5b5b4eed
md"
The book's brms results are an intercept of 0.61 (sd 0.79) and a slope of 6.37 (sd 2.58), close to the model above. The prior is now on ``a_c`` rather than ``a``, so the two models are not identical. The posterior correlation between intercept and slope:
"

# ╔═╡ 676d7cd4-da8f-409d-8969-b60e54e16808
let
	post1c = posterior_df(fit1c)
	(uncentered = cor(post1.a, post1.b), centered = cor(post1c.a_c, post1c.b))
end

# ╔═╡ 72cc609d-a5ea-4928-8e06-942398e659da
md" ### Exercise 3.4: fitting the model to simulated data."

# ╔═╡ fba6cd1d-5d38-4bee-a8c1-5aeb34b1b869
md"
The book's next step, not shown in Section 3.5, is to check the computation by fitting the model to data simulated from it. Here we simulate 100 datasets with the same doses and batch sizes, from ``a = 0.6`` and ``b = 6.5`` (close to the posterior means), fit the model to each, and check how often the 90% posterior intervals contain these values. A single fit tells us little; the coverage over many fits tells us whether the inference is calibrated (for parameters drawn from the prior it would be exactly 90%, see Chapter 14).
"

# ╔═╡ c50c19e6-e752-4da7-9129-c1141aa7ffa6
sim_check = let
	rng = Xoshiro(34)
	a_true, b_true = 0.6, 6.5
	p = logistic.(a_true .+ b_true .* bioassay.dose)
	rows = map(1:100) do k
		y_sim = rand.(rng, Binomial.(bioassay.batch_size, p))
		post = posterior_df(stan(m_bioassay1, Sample(); data = merge(bioassay_data, (y = y_sim,)), seed = k))
		(a_in = quantile(post.a, 0.05) <= a_true <= quantile(post.a, 0.95),
		 b_in = quantile(post.b, 0.05) <= b_true <= quantile(post.b, 0.95),
		 b_median = median(post.b))
	end
	DataFrame(rows)
end;

# ╔═╡ 2b9adade-f12e-49de-a361-22f08665bb7e
(coverage_a = mean(sim_check.a_in), coverage_b = mean(sim_check.b_in),
 median_of_b_medians = median(sim_check.b_median))

# ╔═╡ 9f3eba5d-bca0-4074-bce0-733d65822ecd
md" ### Exercises 3.1 and 3.2: the random allocation game."

# ╔═╡ 2265758f-72fd-455d-9d25-4daee6ba4288
md"
Each participant rolls a die in private and wins a prize on a 4, 5 or 6. Of 171 participants, 111 claim the prize. An honest participant claims with probability 1/2, a dishonest one always claims. With a proportion ``p`` of honest participants, the probability of a claim is ``\theta = p/2 + (1 - p) = 1 - p/2``. With a uniform prior on ``p``:
"

# ╔═╡ ac275bd4-74ad-4387-9066-a21c7ca02642
stan_honesty = "
data {
  int<lower=0> n;
  int<lower=0, upper=n> y;
  int<lower=0> n_next;
}
parameters {
  real<lower=0, upper=1> p;
}
model {
  p ~ uniform(0, 1);
  y ~ binomial(n, 1 - p / 2);
}
generated quantities {
  int y_next = binomial_rng(n_next, 1 - p / 2);
}
";

# ╔═╡ dc7715a3-9216-4ddb-9fdc-12ed7192282c
begin
	m_honesty = StanModel("honesty", stan_honesty)
	fit_honesty = stan(m_honesty, Sample(); data = (n = 171, y = 111, n_next = 10), seed = 1)
	post_honesty = posterior_df(fit_honesty)
	fit_summary(fit_honesty, [:p, :y_next])
end

# ╔═╡ 48263500-099d-49a2-b140-57b00c3d8c39
md"
Exercise 3.2 asks to compare with a grid approximation, evaluating the posterior at ``p = 0, 0.01, \ldots, 1``:
"

# ╔═╡ f34630d9-0244-48b2-9e4b-03c6c2946b81
grid_honesty = let
	p = 0:0.01:1
	logpost = logpdf.(Binomial.(171, 1 .- p ./ 2), 111)
	w = exp.(logpost .- maximum(logpost)); w ./= sum(w)
	(p = collect(p), w = w)
end;

# ╔═╡ e73ed487-55a7-40ae-b6fb-805b75d7a57a
let
	gm = sum(grid_honesty.p .* grid_honesty.w)
	gsd = sqrt(sum((grid_honesty.p .- gm) .^ 2 .* grid_honesty.w))
	cdf = cumsum(grid_honesty.w)
	gq(q) = grid_honesty.p[findfirst(>=(q), cdf)]
	mcse = fit_summary(fit_honesty, [:p]).MCSE[1]
	DataFrame(method = ["Stan (NUTS)", "grid"],
		mean = [mean(post_honesty.p), gm], sd = [std(post_honesty.p), gsd],
		q05 = [quantile(post_honesty.p, 0.05), gq(0.05)], q95 = [quantile(post_honesty.p, 0.95), gq(0.95)],
		mcse_of_mean = [mcse, missing])
end

# ╔═╡ fed8716b-0f90-4f84-a2e5-4420f41149f8
md"
The two means differ by about the Monte Carlo standard error of the Stan estimate (the grid also has a discretization error of its own). The posterior predictive distribution of the number of claims among the next 10 participants (exercise 3.1(b)) comes from the generated quantity `y_next`:
"

# ╔═╡ 9e4cf292-0828-448b-884b-08443d1b5c61
let
	f = Figure(; size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "Prize claims among the next 10 participants", ylabel = "Probability", xticks = 0:10)
	counts = [mean(post_honesty.y_next .== k) for k in 0:10]
	barplot!(ax, 0:10, counts; color = :grey60)
	f
end

# ╔═╡ Cell order:
# ╠═861051c1-a048-4c3e-b39e-81e0761795fa
# ╠═96370e24-4938-4527-a76d-f85868e11431
# ╠═321eecf9-c7b3-4ae6-b5db-ce3cb8c54381
# ╟─fc7e5d4e-1a2d-44c7-ba9c-21f933de6711
# ╟─5244fc8a-0a87-4b4e-ba2b-1cea3e57d1cc
# ╠═836a2e03-0475-432c-bf68-dd35cf085efc
# ╟─b8863ff7-9fb4-4b80-8185-e8550c9c6b81
# ╟─3f891d8f-1b09-4317-9a53-be6d1136c1bb
# ╟─afa19b56-e5b8-467f-8530-482c3687e58d
# ╠═d212a690-b320-4a3c-8269-24c340bfe943
# ╠═ead6234d-ba20-4082-ba03-ac88e6436ff0
# ╠═48d30ac8-db4c-4dc4-b1c8-ba2bed275b4c
# ╟─c4622309-4b40-48ff-b286-571ff20f1e2c
# ╠═080309d6-5148-4520-aaa5-790b67304b5d
# ╟─13837488-b537-4149-8248-4587541b8323
# ╠═fdd75e73-9205-46ff-a699-8682e9af70f7
# ╟─4a78078b-5989-4a8f-975e-781db12a0e14
# ╠═dff5f8dd-b9ff-42a0-a8f8-c5f8c08ce2b0
# ╟─c9448f84-efc1-4ed1-bed9-745d32d6d442
# ╟─59c5695d-a06f-4f72-bf66-306cde08901a
# ╠═1027bac2-8fc9-404b-ac20-5343e69ca7d9
# ╟─02f5b66b-e9db-4584-b350-704d1867341a
# ╠═d2d20098-6847-4efd-81a1-8a8dc7f906ea
# ╠═4776b7e3-5b0c-4130-b510-ff2b2c8ec362
# ╟─4d472f8b-f706-4602-b1f7-0aa49ff77cf4
# ╠═2bcd7b2e-4187-4907-bcd3-2c9e023501a7
# ╟─befcb959-d9d1-43fa-ada0-8d08c815d4c1
# ╠═d7405276-8e48-47f3-853b-9aeb974e897f
# ╠═807f0c0d-9126-4743-9a7f-9372eb3e7ff1
# ╟─7ca65d71-a010-4512-896e-8c197a6969de
# ╠═a4c42e67-f326-4f32-9fdf-7b4e3c19d506
# ╟─c0d9be8f-69c4-47ce-92e1-a45277fb243d
# ╟─4451a7b1-549e-4018-962a-64c6f34e02ab
# ╠═2cd67427-c1f5-495b-b8f1-c04b6c3d9e11
# ╟─2ab74028-3590-43f3-baa0-d7a45709f4be
# ╠═f0481c7e-4566-487e-9fab-1557bc130e81
# ╟─07c19d5d-9e39-4771-9ab4-322ba7cc09fe
# ╟─de085b26-a0f7-4006-bbe9-493518d158b4
# ╠═aa1c1b95-4ced-45b4-9e9b-283d8a1b0e34
# ╟─549a9ce1-0b6c-488d-b5e7-647103822299
# ╟─5cb74fca-eb21-407f-ace0-b4667c32b267
# ╟─7a464396-2d11-4372-88d9-2652851c0c01
# ╠═68e67900-186b-4a54-bf9f-e4327a55dd3b
# ╠═ab01ab4b-00fc-4530-8d13-e8734ee8f789
# ╟─6cec8474-a930-4627-b6e6-a0da5b5b4eed
# ╠═676d7cd4-da8f-409d-8969-b60e54e16808
# ╟─72cc609d-a5ea-4928-8e06-942398e659da
# ╟─fba6cd1d-5d38-4bee-a8c1-5aeb34b1b869
# ╠═c50c19e6-e752-4da7-9129-c1141aa7ffa6
# ╠═2b9adade-f12e-49de-a361-22f08665bb7e
# ╟─9f3eba5d-bca0-4074-bce0-733d65822ecd
# ╟─2265758f-72fd-455d-9d25-4daee6ba4288
# ╠═ac275bd4-74ad-4387-9066-a21c7ca02642
# ╠═dc7715a3-9216-4ddb-9fdc-12ed7192282c
# ╟─48263500-099d-49a2-b140-57b00c3d8c39
# ╠═f34630d9-0244-48b2-9e4b-03c6c2946b81
# ╠═e73ed487-55a7-40ae-b6fb-805b75d7a57a
# ╟─fed8716b-0f90-4f84-a2e5-4420f41149f8
# ╠═9e4cf292-0828-448b-884b-08443d1b5c61
