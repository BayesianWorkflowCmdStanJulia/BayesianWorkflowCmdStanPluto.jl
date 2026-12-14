### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 9ca69d3a-1c41-43df-998b-9fff9574c28b
using Pkg

# ╔═╡ 4cb0698a-9a6a-4737-b8ce-dfe8d3feeef7
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 6a3878bb-b04a-445b-94c1-0590d4e07c80
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 86176de8-2a94-4b37-8a01-e4712c06d8ae
md" ## Chapter 6.5 - Using simulations: exercises."

# ╔═╡ 5ba55b88-7cef-43a5-86c8-6f0b8986f4db
md" ##### Set page layout for notebook."

# ╔═╡ 67cd1c2c-511a-4339-9331-dd85bffdeebf
notebook_layout()

# ╔═╡ 85ad69a9-2e5e-4145-beb2-faac19aafd3c
md"""
Worked versions of exercises 6.4 (a linear model fit to data with ``t_4`` errors), 6.6 (exact, rounded and censored observations) and 6.7-6.8 (a Latin square experiment, on the original and the log scale). These are not in the book's code.
"""

# ╔═╡ b5637a17-2b20-4533-8ee6-391a9e895211
md" ### Exercise 6.4: coverage of 50% intervals when the errors are ``t_4``."

# ╔═╡ 67e0b935-7127-4f21-a36f-012f999eb3cb
md"
``y = 3 + 0.1 x_1 + 0.5 x_2 + \text{error}``, with ``x_1 = 1, \ldots, 100``, ``x_2`` equally likely 0 or 1, and errors ``t_4`` with scale 5, fit with a normal linear regression (flat priors).
"

# ╔═╡ 4649cd67-28cb-4201-9596-0f82e09d1966
stan_linear2 = "
data {
  int<lower=0> N;
  vector[N] x1;
  vector[N] x2;
  vector[N] y;
}
parameters {
  real b0, b1, b2;
  real<lower=0> sigma;
}
model {
  y ~ normal(b0 + b1 * x1 + b2 * x2, sigma);
}
";

# ╔═╡ 6dbde76a-c6a4-4d4b-ad49-016a05dfaf0f
begin
	m_linear2 = StanModel("linear2", stan_linear2)
	truth = (b0 = 3.0, b1 = 0.1, b2 = 0.5)
	function simulate_t(seed)
		rng = Xoshiro(seed)
		x1 = collect(1.0:100.0)
		x2 = Float64.(rand(rng, Bool, 100))
		(N = 100, x1 = x1, x2 = x2, y = truth.b0 .+ truth.b1 .* x1 .+ truth.b2 .* x2 .+ 5 .* rand(rng, TDist(4), 100))
	end
	function covered_50(seed)
		post = posterior_df(stan(m_linear2, Sample(; num_samples = 500); data = simulate_t(seed), seed = seed))
		NamedTuple(k => quantile(post[:, string(k)], 0.25) <= v <= quantile(post[:, string(k)], 0.75) for (k, v) in pairs(truth))
	end
end;

# ╔═╡ 4e5b1750-ac2e-422e-bdb9-4126a20e94c0
md"
(a) One simulated dataset:
"

# ╔═╡ 21a48889-8999-4dfb-bfa9-877f11aa5bd4
covered_50(1)

# ╔═╡ 01943965-cf52-4689-bb39-2904829b55e0
md"
(b) 100 replications; with correct coverage each share would be near 0.5 (± 0.05 from simulation variability):
"

# ╔═╡ a54d68d0-5f3e-4a08-93a7-aaafa969f7e9
coverage_t4 = combine(DataFrame(covered_50.(1:100)), All() .=> mean; renamecols = false)

# ╔═╡ f99f9ca1-0e60-41e6-8f60-5987e6ef4ba2
md"
The coverage of the coefficients stays close to nominal: with 100 data points the least-squares coefficients are close to normal even when the errors are not.
"

# ╔═╡ 76455165-5002-488e-9405-c0fd5a730a58
md" ### Exercise 6.6: exact, rounded and censored observations."

# ╔═╡ 49dac56b-2554-4875-a113-bc5e8f1951f9
md"
``y_i \sim \text{normal}(\alpha + \beta x_i, \sigma)`` with flat priors. Exact values contribute the normal density, rounded values the probability of their rounding interval, censored values the probability beyond the bound.
"

# ╔═╡ 125daf2b-9ccc-4b93-a8f4-c1f704516fc0
begin
	exact = (x = [0.0, 1, 2, 3, 7], y = [108.0, 124, 142, 138, 163])
	rounded = (x = [2.0, 7], lower = [125.0, 155], upper = [135.0, 165])
	below = (x = [6.0], U = [150.0])          # y less than U
	above = (x = [11.0, 15], L = [200.0, 200])  # y more than L
end;

# ╔═╡ 15ad85b0-4dd2-4579-a7be-d995f12ce84a
stan_mixed_obs = "
data {
  int N_exact, N_round, N_below, N_above;
  vector[N_exact] x_exact;
  vector[N_exact] y_exact;
  vector[N_round] x_round;
  vector[N_round] lo;
  vector[N_round] hi;
  vector[N_below] x_below;
  vector[N_below] U;
  vector[N_above] x_above;
  vector[N_above] L;
}
parameters {
  real alpha, beta;
  real<lower=0> sigma;
}
model {
  y_exact ~ normal(alpha + beta * x_exact, sigma);
  for (i in 1:N_round)
    target += log_diff_exp(normal_lcdf(hi[i] | alpha + beta * x_round[i], sigma),
                           normal_lcdf(lo[i] | alpha + beta * x_round[i], sigma));
  for (i in 1:N_below)
    target += normal_lcdf(U[i] | alpha + beta * x_below[i], sigma);
  for (i in 1:N_above)
    target += normal_lccdf(L[i] | alpha + beta * x_above[i], sigma);
}
";

# ╔═╡ ca1432ef-873a-4369-8653-e9fc75ac3bd9
begin
	mixed_data = (N_exact = 5, N_round = 2, N_below = 1, N_above = 2,
		x_exact = exact.x, y_exact = exact.y, x_round = rounded.x, lo = rounded.lower, hi = rounded.upper,
		x_below = below.x, U = below.U, x_above = above.x, L = above.L)
	fit_mixed = stan(StanModel("mixed_obs", stan_mixed_obs), Sample(; num_samples = 250); data = mixed_data, seed = 1)
	post_mixed = posterior_df(fit_mixed)
	DataFrame(parameter = ["alpha", "beta", "sigma"],
		median = [median(post_mixed[:, p]) for p in ("alpha", "beta", "sigma")],
		q25 = [quantile(post_mixed[:, p], 0.25) for p in ("alpha", "beta", "sigma")],
		q75 = [quantile(post_mixed[:, p], 0.75) for p in ("alpha", "beta", "sigma")])
end

# ╔═╡ 68b2efce-7c46-4bae-b4e4-50dec336a2c3
md"
(1000 draws: 4 chains of 250.) The two observations above 200 at ``x = 11`` and ``15`` pull the slope up compared with a fit to the exact values alone:
"

# ╔═╡ 64360d9d-bd8a-4498-86b1-62a6c517d528
let
	X = [ones(5) exact.x]
	(least_squares_exact_only = X \ exact.y,)
end

# ╔═╡ 4268e242-49b4-47b6-8fda-05dc9b3fdba0
md" ### Exercises 6.7-6.8: a Latin square experiment."

# ╔═╡ caf16520-a18c-4af7-bf5b-16f5adae9dfb
md"
Millet yields (grams per inch of spacing) in a 5 × 5 Latin square (Snedecor and Cochran, 1989); treatments A-E are row spacings of 2, 4, 6, 8 and 10 inches.
"

# ╔═╡ a68fcaac-aec9-497d-a22f-7a0d99082530
millet = let
	layout = ["B" "E" "A" "C" "D"; "D" "A" "E" "B" "C"; "E" "B" "C" "D" "A"; "A" "C" "D" "E" "B"; "C" "D" "B" "A" "E"]
	yields = [257 230 279 287 202; 245 283 245 280 260; 182 252 280 246 250; 203 204 227 193 259; 231 271 266 334 338]
	DataFrame(row = vec(repeat(1:5, 1, 5)), col = vec(repeat((1:5)', 5, 1)),
		treatment = vec(layout), spacing = 2 .* (Int.(first.(vec(layout))) .- Int('A') .+ 1), y = Float64.(vec(yields)))
end

# ╔═╡ db6f8d2c-dd8b-45db-9116-61a519ab2cae
md"
``y_i \sim \text{normal}(\mu + r_{\text{row}[i]} + c_{\text{col}[i]} + t_{\text{trt}[i]}, \sigma)``, with each batch of effects normal(0, ``s_{\text{batch}}``). Priors: ``\mu \sim \text{normal}(250, 100)`` and all scales half-normal(0, 50), weak given yields of about 250 that vary by tens. Non-centered parameterization. The generated quantities give the pointwise log likelihood for LOO; a `log_scale` flag fits the model to ``\log y`` instead, with priors scaled to match (sd 50 on the original scale is about 0.2 on the log scale near 250), and adds the Jacobian ``-\log y`` so that both models are compared on the scale of ``y``.
"

# ╔═╡ fb227351-c1ac-49e2-907b-6f88f8a71a3a
stan_latin_square = "
data {
  int<lower=0> N;
  array[N] int<lower=1, upper=5> row, col, trt;
  vector<lower=0>[N] y;
  int<lower=0, upper=1> log_scale;
}
transformed data {
  vector[N] y_model = log_scale ? log(y) : y;
  real loc = log_scale ? log(250) : 250;
  real scale = log_scale ? 0.2 : 50;
}
parameters {
  real mu;
  vector<lower=0>[4] s;  // rows, columns, treatments, residual
  vector[5] r_raw, c_raw, t_raw;
}
transformed parameters {
  vector[5] r = s[1] * r_raw;
  vector[5] c = s[2] * c_raw;
  vector[5] t = s[3] * t_raw;
}
model {
  mu ~ normal(loc, 2 * scale);
  s ~ normal(0, scale);
  r_raw ~ std_normal();
  c_raw ~ std_normal();
  t_raw ~ std_normal();
  y_model ~ normal(mu + r[row] + c[col] + t[trt], s[4]);
}
generated quantities {
  vector[N] log_lik;
  for (i in 1:N)
    log_lik[i] = normal_lpdf(y_model[i] | mu + r[row[i]] + c[col[i]] + t[trt[i]], s[4])
                 - (log_scale ? log(y[i]) : 0);
}
";

# ╔═╡ 1e8d3298-6790-4492-9263-dd27e76ab14d
begin
	m_latin = StanModel("latin_square", stan_latin_square)
	latin_data(log_scale) = (N = 25, row = millet.row, col = millet.col,
		trt = Int.(first.(millet.treatment)) .- Int('A') .+ 1, y = millet.y, log_scale = log_scale)
	fit_latin = stan(m_latin, Sample(; delta = 0.99); data = latin_data(0), seed = 1)
	fit_latin_log = stan(m_latin, Sample(; delta = 0.99); data = latin_data(1), seed = 1)
	fit_summary(fit_latin, [:mu, :s, :t])[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%"), :R_hat]]
end

# ╔═╡ 7b1e7457-8f7e-406a-b810-4cb3a2b53db6
sampler_diagnostics(fit_latin)

# ╔═╡ f7fce7e3-6fa4-4648-8bbd-c2ace9058d10
let
	post = posterior_df(fit_latin)
	f = Figure(; size = (1000, 400))
	ax = Axis(f[1, 1]; title = "Treatment effects (posterior median, 50% and 90%)", xlabel = "Spacing (inches)", ylabel = "Effect on yield")
	for k in 1:5
		t = post[:, "t.$k"]
		lines!(ax, [2k, 2k], quantile(t, [0.05, 0.95]); color = :red, linewidth = 1)
		lines!(ax, [2k, 2k], quantile(t, [0.25, 0.75]); color = :red, linewidth = 4)
	end
	scatter!(ax, 2 .* (1:5), [median(post[:, "t.$k"]) for k in 1:5]; color = :black)
	ax = Axis(f[1, 2]; title = "Data and fitted values", xlabel = "Fitted yield", ylabel = "Observed yield")
	fitted = [median(post.mu .+ post[:, "r.$(r.row)"] .+ post[:, "c.$(r.col)"] .+ post[:, "t.$(Int(r.treatment[1]) - Int('A') + 1)"]) for r in eachrow(millet)]
	scatter!(ax, fitted, millet.y; color = :black)
	text!(ax, fitted, millet.y; text = millet.treatment, offset = (4, 0), fontsize = 11)
	ablines!(ax, 0, 1; color = :grey, linestyle = :dash)
	f
end

# ╔═╡ a8b5c002-01bd-4296-ad41-14377c78fb1c
md"
The scale of the treatment effects is small compared with the rows, columns and residual: 25 plots say little about spacing. Comparing the two scales with PSIS-LOO (on the scale of ``y``, thanks to the Jacobian):
"

# ╔═╡ 2c0305fa-c644-41b6-8405-7bb614e2057e
let
	rows = map(["original scale" => fit_latin, "log scale" => fit_latin_log]) do (name, fit)
		ll = Matrix(select(posterior_df(fit), r"^log_lik"))
		loo, loos, ks = psisloo(ll)
		(model = name, elpd_loo = loo, max_pareto_k = maximum(ks))
	end
	DataFrame(rows)
end

# ╔═╡ Cell order:
# ╠═9ca69d3a-1c41-43df-998b-9fff9574c28b
# ╠═4cb0698a-9a6a-4737-b8ce-dfe8d3feeef7
# ╠═6a3878bb-b04a-445b-94c1-0590d4e07c80
# ╟─86176de8-2a94-4b37-8a01-e4712c06d8ae
# ╟─5ba55b88-7cef-43a5-86c8-6f0b8986f4db
# ╠═67cd1c2c-511a-4339-9331-dd85bffdeebf
# ╟─85ad69a9-2e5e-4145-beb2-faac19aafd3c
# ╟─b5637a17-2b20-4533-8ee6-391a9e895211
# ╟─67e0b935-7127-4f21-a36f-012f999eb3cb
# ╠═4649cd67-28cb-4201-9596-0f82e09d1966
# ╠═6dbde76a-c6a4-4d4b-ad49-016a05dfaf0f
# ╟─4e5b1750-ac2e-422e-bdb9-4126a20e94c0
# ╠═21a48889-8999-4dfb-bfa9-877f11aa5bd4
# ╟─01943965-cf52-4689-bb39-2904829b55e0
# ╠═a54d68d0-5f3e-4a08-93a7-aaafa969f7e9
# ╟─f99f9ca1-0e60-41e6-8f60-5987e6ef4ba2
# ╟─76455165-5002-488e-9405-c0fd5a730a58
# ╟─49dac56b-2554-4875-a113-bc5e8f1951f9
# ╠═125daf2b-9ccc-4b93-a8f4-c1f704516fc0
# ╠═15ad85b0-4dd2-4579-a7be-d995f12ce84a
# ╠═ca1432ef-873a-4369-8653-e9fc75ac3bd9
# ╟─68b2efce-7c46-4bae-b4e4-50dec336a2c3
# ╠═64360d9d-bd8a-4498-86b1-62a6c517d528
# ╟─4268e242-49b4-47b6-8fda-05dc9b3fdba0
# ╟─caf16520-a18c-4af7-bf5b-16f5adae9dfb
# ╠═a68fcaac-aec9-497d-a22f-7a0d99082530
# ╟─db6f8d2c-dd8b-45db-9116-61a519ab2cae
# ╠═fb227351-c1ac-49e2-907b-6f88f8a71a3a
# ╠═1e8d3298-6790-4492-9263-dd27e76ab14d
# ╠═7b1e7457-8f7e-406a-b810-4cb3a2b53db6
# ╠═f7fce7e3-6fa4-4648-8bbd-c2ace9058d10
# ╟─a8b5c002-01bd-4296-ad41-14377c78fb1c
# ╠═2c0305fa-c644-41b6-8405-7bb614e2057e
