### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 80653ad6-b662-4ace-8b7b-7d2429150f82
using Pkg

# ╔═╡ 2b7dba18-c30f-4a75-a1b7-db12b32f975f
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 62890f1e-6e94-4b9d-910c-8365cd7fd67b
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 549afae2-3e6c-4412-9ff3-9eb43a0d56aa
md" ## Chapter 19.4 - Building up to a hierarchical model, coronavirus testing: prior sensitivity analysis."

# ╔═╡ fa1f95ff-5a98-4e2c-a1c3-d4e18c326484
md" ##### Set page layout for notebook."

# ╔═╡ 04022d07-9b13-4111-ac11-250c7e91ce84
notebook_layout()

# ╔═╡ 88d6b585-a896-4ffc-8686-8039c0304c0f
md"""
Section 19.4 of the book: the posterior of the prevalence as a function of the prior scales ``\tau_\gamma`` and ``\tau_\delta`` of the specificity and sensitivity hyperparameters, by re-running MCMC 55 times (Figure 19.5).
"""

# ╔═╡ 42d9774d-1193-43c7-b3ee-ea9986820e0d
md"
The Stan program has the same hierarchical model (here also the sensitivity and specificity of the prevalence study are drawn from the population distributions), with ``\sigma_\delta \sim \text{normal}^+(0, \tau_\delta)`` and ``\sigma_\gamma \sim \text{normal}^+(0, \tau_\gamma)`` as data.
"

# ╔═╡ 5ac91e19-8e03-4306-9c4e-73f5a234e927
stan_prior_sensitivity = "
data {
  int<lower = 0> K_pos;
  array[K_pos] int<lower = 0> N_pos;
  array[K_pos] int<lower = 0> n_pos;

  int<lower = 0> K_neg;
  array[K_neg] int<lower = 0> N_neg;
  array[K_neg] int<lower = 0> n_neg;

  int<lower = 0> K_unk;
  array[K_unk] int<lower = 0> N_unk;
  array[K_unk] int<lower = 0> n_unk;

  real<lower = 0> sigma_sigma_logit_sens;
  real<lower = 0> sigma_sigma_logit_spec;
}
parameters {
  real mu_logit_sens;
  real mu_logit_spec;
  real<lower = 0> sigma_logit_sens;
  real<lower = 0> sigma_logit_spec;

  vector<offset = mu_logit_sens,
         multiplier = sigma_logit_sens>[K_pos] logit_sens;
  vector<offset = mu_logit_spec,
         multiplier = sigma_logit_spec>[K_neg] logit_spec;
  vector<offset = mu_logit_sens,
         multiplier = sigma_logit_sens>[K_unk] logit_sens_unk;
  vector<offset = mu_logit_spec,
         multiplier = sigma_logit_spec>[K_unk] logit_spec_unk;

  real<lower = 0, upper = 1> pi;
}
transformed parameters {
  vector[K_pos] sens = inv_logit(logit_sens);
  vector[K_neg] spec = inv_logit(logit_spec);
  vector[K_unk] sens_unk = inv_logit(logit_sens_unk);
  vector[K_unk] spec_unk = inv_logit(logit_spec_unk);
}
model {
  mu_logit_sens ~ normal(4, 2);
  sigma_logit_sens ~ normal(0, sigma_sigma_logit_sens);
  logit_sens ~ normal(mu_logit_sens, sigma_logit_sens);
  n_pos ~ binomial_logit(N_pos, logit_sens);

  mu_logit_spec ~ normal(4, 2);
  sigma_logit_spec ~ normal(0, sigma_sigma_logit_spec);
  logit_spec ~ normal(mu_logit_spec, sigma_logit_spec);
  n_neg ~ binomial_logit(N_neg, logit_spec);

  pi ~ uniform(0, 1);
  logit_sens_unk ~ normal(mu_logit_sens, sigma_logit_sens);
  logit_spec_unk ~ normal(mu_logit_spec, sigma_logit_spec);
  n_unk ~ binomial(N_unk, pi * sens_unk + (1 - pi) * (1 - spec_unk));
}
";

# ╔═╡ b72ac227-97f5-460b-a39d-da4b818e8774
begin
	sens_df = DataFrame(pos_tests = [78, 27, 25], tests = [85, 37, 35])
	spec_df = DataFrame(neg_tests = [368, 30, 70, 1102, 300, 311, 500, 198, 99, 29, 146, 105, 50],
		tests = [371, 30, 70, 1102, 300, 311, 500, 200, 99, 31, 150, 108, 52])
	ps_data = (K_pos = 3, N_pos = sens_df.tests, n_pos = sens_df.pos_tests, K_neg = 13, N_neg = spec_df.tests, n_neg = spec_df.neg_tests,
		K_unk = 1, N_unk = [3330], n_unk = [50])
	m_ps = StanModel("prior_sensitivity", stan_prior_sensitivity)
end;

# ╔═╡ 1654bb33-6d06-4ec0-b52d-0ee1e42997fc
md"
55 fits: ``\tau_\delta \in \{0.01, 0.25, 0.5, 0.75, 1\}`` and ``\tau_\gamma \in \{0.01, 0.1, \dots, 1\}``. The book uses 50,000 warmup and 50,000 draws per chain; here 10,000 of each, with 4 fits at a time.
"

# ╔═╡ 0511d05e-5ebf-4f12-b8a0-8e76a35f2490
begin
	sigma_senss = [0.01, 0.25, 0.5, 0.75, 1.0]
	sigma_specs = [0.01; 0.1:0.1:1.0]
	grid = [(s, g) for s in sigma_senss for g in sigma_specs]
	t_grid = @elapsed ribbon = asyncmap(grid; ntasks = 4) do (s, g)
		res = stan(m_ps, Sample(; num_samples = 10_000, num_warmup = 10_000, delta = 0.95);
			data = merge(ps_data, (sigma_sigma_logit_sens = s, sigma_sigma_logit_spec = g)), seed = 1234)
		pis = posterior_df(res).pi
		(sigma_sens = s, sigma_spec = g, prev05 = quantile(pis, 0.05), prev50 = quantile(pis, 0.5), prev95 = quantile(pis, 0.95),
		 divergent = sum(sampler_diagnostics(res).divergent))
	end
	ribbon_df = DataFrame(ribbon)
	(fits = length(grid), seconds = round(t_grid; digits = 1), total_divergent = sum(ribbon_df.divergent))
end

# ╔═╡ ba89d3a3-a291-44e2-aa41-cfecaca9e3b9
md" #### Figure 19.5: posterior median and central 90% interval of the prevalence, against the prior scales."

# ╔═╡ d7121881-0dc7-4bee-b839-53dfff7b0c90
let
	f = Figure(; size = (1100, 330))
	for (c, s) in enumerate(sigma_senss)
		d = ribbon_df[ribbon_df.sigma_sens .== s, :]
		ax = Axis(f[1, c]; title = "sensitivity hyperprior = $s", xlabel = "specificity hyperprior", ylabel = c == 1 ? "prevalence" : "",
			yscale = log10, yticks = ([0.001, 0.01, 0.1, 1], ["0.001", "0.010", "0.100", "1.000"]), xticks = 0.1:0.2:0.9)
		band!(ax, d.sigma_spec, d.prev05, d.prev95; color = (:grey, 0.15))
		lines!(ax, d.sigma_spec, d.prev50; color = :black)
		lines!(ax, d.sigma_spec, d.prev05; color = :darkgrey, linewidth = 0.5)
		lines!(ax, d.sigma_spec, d.prev95; color = :darkgrey, linewidth = 0.5)
		limits!(ax, 0, 1, 0.0009, 1.1)
		c > 1 && hideydecorations!(ax; grid = false, ticks = false)
	end
	f
end

# ╔═╡ 572c8262-f95a-4a0b-bc58-9741c0b5d94c
unstack(select(ribbon_df, :sigma_sens, :sigma_spec, :prev95 => ByRow(x -> round(x; digits = 3)) => :prev95), :sigma_sens, :prev95; renamecols = s -> "tau_sens=$s")

# ╔═╡ 11a4fa6c-05fa-4615-ba01-b49b3f4598d9
md"
(The table gives the 95% quantile of the prevalence.) The number of divergent transitions per fit (of 40,000 draws):
"

# ╔═╡ f76f80e3-2ac5-4694-8124-4cb43f171138
unstack(select(ribbon_df, :sigma_sens, :sigma_spec, :divergent), :sigma_sens, :divergent; renamecols = s -> "tau_sens=$s")

# ╔═╡ 4944995e-646d-4ca7-8330-3c57fc05d0d3
md"
Many fits have divergent transitions. With ``\tau_\delta = 0.01`` and ``\tau_\gamma`` between 0.1 and 0.3, one chain of four has only divergent transitions (10,000): it is stuck in the neck of the funnel of ``\sigma_\delta`` near 0, and those fits are not reliable (although their quantiles look like their neighbors'). With the wide ``\tau_\delta = 1`` the posterior has long tails, with thousands of divergences in some fits; the erratic upper ends of the intervals there are the Monte Carlo noise that the book also mentions for the rightmost panel. A non-centered parameterization, or the book's 50,000 draws, would be needed for a cleaner figure. As in the book, the posterior median of the prevalence is not sensitive to the prior scales, but the interval is. When ``\tau_\gamma`` is very small, the specificities are pooled and the uncertainty is artificially small. When the sensitivity hyperprior is wide, the upper end of the interval is barely constrained, because only three studies inform the variation of the sensitivity: a wide hyperprior on a hierarchical scale can dominate the data. Values around ``\tau_\gamma = \tau_\delta = 0.5`` are weakly informative here, consistent with inter-site variation of sensitivity of roughly 73% to 99.3% and specificity 88% to 99.75%.

Power scaling with importance sampling (notebook 19.02) took seconds; this brute-force analysis needs 55 MCMC runs.
"

# ╔═╡ Cell order:
# ╠═80653ad6-b662-4ace-8b7b-7d2429150f82
# ╠═2b7dba18-c30f-4a75-a1b7-db12b32f975f
# ╠═62890f1e-6e94-4b9d-910c-8365cd7fd67b
# ╟─549afae2-3e6c-4412-9ff3-9eb43a0d56aa
# ╟─fa1f95ff-5a98-4e2c-a1c3-d4e18c326484
# ╠═04022d07-9b13-4111-ac11-250c7e91ce84
# ╟─88d6b585-a896-4ffc-8686-8039c0304c0f
# ╟─42d9774d-1193-43c7-b3ee-ea9986820e0d
# ╠═5ac91e19-8e03-4306-9c4e-73f5a234e927
# ╠═b72ac227-97f5-460b-a39d-da4b818e8774
# ╟─1654bb33-6d06-4ec0-b52d-0ee1e42997fc
# ╠═0511d05e-5ebf-4f12-b8a0-8e76a35f2490
# ╟─ba89d3a3-a291-44e2-aa41-cfecaca9e3b9
# ╠═d7121881-0dc7-4bee-b839-53dfff7b0c90
# ╠═572c8262-f95a-4a0b-bc58-9741c0b5d94c
# ╟─11a4fa6c-05fa-4615-ba01-b49b3f4598d9
# ╠═f76f80e3-2ac5-4694-8124-4cb43f171138
# ╟─4944995e-646d-4ca7-8330-3c57fc05d0d3
