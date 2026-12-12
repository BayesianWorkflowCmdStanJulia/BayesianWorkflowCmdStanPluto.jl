### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 95088ca9-fc13-4088-be0d-f46182835ae9
using Pkg

# ╔═╡ e31bce27-a711-4133-92b9-b17f7702ee7c
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ d0909f3e-6800-4f22-92ca-8b1fc2283809
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, data and CmdStan.jl
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 13375661-75c8-4795-8a7d-f91891710aa9
md" ## Chapter 15.6 - Statistical modeling as software development: exercises."

# ╔═╡ 76e4e872-7c54-4f33-b00d-a1b2a4521eac
md" ##### Set page layout for notebook."

# ╔═╡ b9940bb6-728c-44ce-8e3a-50d4cf3df2d7
notebook_layout()

# ╔═╡ 7fb9a608-704e-424b-97d1-e4a434fdc5de
md"""
Exercises 15.1 to 15.4: exercise 3.1 (the random allocation game) turned into a function with input checks, refactoring with unit tests, an unreadable version of a Stan program, and Stan's pedantic mode.
"""

# ╔═╡ 69ff82d6-9393-40c1-85ef-93e58f127192
# A minimal test helper: runs each named check and reports pass, fail or error.
function run_checks(checks::Vector{<:Pair})
	DataFrame(map(checks) do (name, f)
		result = try
			f() ? "pass" : "FAIL"
		catch e
			"error: " * sprint(showerror, e)[1:min(end, 80)]
		end
		(check = name, result = result)
	end)
end;

# ╔═╡ 480f5ae1-5690-41e8-9924-9076b4b89828
md" ### Exercise 15.1: the random allocation game as a function."

# ╔═╡ b40e58fb-7a1d-4a04-95ec-b178c5c322e9
md"
Exercise 3.1: ``n`` participants each roll a die in private and win a prize on 4, 5 or 6; an honest participant claims with probability 1/2, a dishonest one always. With a proportion ``p`` of honest participants, a claim has probability ``1 - p/2``; ``p \sim \text{uniform}(0, 1)``.

(a) and (b) The function checks its inputs before calling Stan and returns the posterior of ``p``:
"

# ╔═╡ c3a6eada-ec77-4b01-9a20-fd4f73a46459
stan_honesty = "
data {
  int<lower=0> n;
  int<lower=0, upper=n> y;
}
parameters {
  real<lower=0, upper=1> p;
}
model {
  p ~ uniform(0, 1);
  y ~ binomial(n, 1 - p / 2);
}
";

# ╔═╡ cd9ef907-6ae1-4aa9-9981-a82c9d5723c5
begin
	m_honesty = StanModel("honesty_15", stan_honesty)
	"""
	    honesty(n, y; seed = 1)

	Posterior summary of the proportion `p` of honest participants when `y` of `n`
	participants claim the prize. `n` and `y` must be integers with `0 ≤ y ≤ n`.
	Warns when `y` is far below `n / 2`, which the model cannot explain.
	"""
	function honesty(n, y; seed = 1)
		(n isa Integer && y isa Integer) || throw(ArgumentError("n and y must be integers, got n = $n, y = $y"))
		n >= 0 || throw(ArgumentError("n must be non-negative, got $n"))
		0 <= y <= n || throw(ArgumentError("y must be between 0 and n = $n, got $y"))
		warning = ""
		if n > 0
			# probability of y or fewer claims if everyone is honest (the most claims-averse case)
			pval = cdf(Binomial(n, 0.5), y)
			pval < 0.001 && (warning = "only $y of $n claims: probability $(round(pval; sigdigits = 2)) even if all are honest; check the data")
		end
		fit = stan(m_honesty, Sample(); data = (n = n, y = y), seed)
		p = posterior_df(fit).p
		(n = n, y = y, mean = mean(p), q5 = quantile(p, 0.05), q95 = quantile(p, 0.95), warning = warning)
	end
end;

# ╔═╡ a6cac309-f0da-42b7-8ab4-e97a2412a517
DataFrame([honesty(171, 111), honesty(10, 0), honesty(10, 10), honesty(0, 0), honesty(10, 5), honesty(200, 50)])

# ╔═╡ e6e288f5-99f9-416e-a63f-8bc7ba7137b6
md"
The extreme cases give sensible answers: ``y = 0`` puts ``p`` near 1 (but the model can not go above 1), ``y = n`` puts it near 0, and ``n = y = 0`` returns the uniform prior (mean 0.5, interval (0.05, 0.95)).
"

# ╔═╡ 20c56ce7-84c6-4656-8159-7ef4a5b4d12f
run_checks([
	"negative n is rejected" => () -> (try honesty(-1, 0); false catch e; e isa ArgumentError end),
	"non-integer y is rejected" => () -> (try honesty(10, 2.5); false catch e; e isa ArgumentError end),
	"y > n is rejected" => () -> (try honesty(10, 11); false catch e; e isa ArgumentError end),
	"negative y is rejected" => () -> (try honesty(10, -1); false catch e; e isa ArgumentError end),
	"n = y = 0 returns the prior" => () -> (h = honesty(0, 0); abs(h.mean - 0.5) < 0.02),
	"posterior mean decreases with y" => () -> issorted([honesty(50, y).mean for y in 25:5:50]; rev = true),
])

# ╔═╡ d116d2e5-3223-46a8-8110-44c08e550382
md"
(c) ``n = 200`` and ``y = 50`` is possible under the binomial model only with a probability of about ``10^{-13}`` even if everyone is honest; the posterior simply piles up at ``p = 1``, which hides the problem. The function should not stop (a fit is still useful for debugging), but it should say loudly that the data contradict the model, as the `warning` field does. The threshold is a choice; here, a tail probability below 0.001 under the most favorable value ``p = 1``.
"

# ╔═╡ 372e315a-60ca-44c2-8ed3-ef0c61b96815
md" ### Exercise 15.2: making code more modular."

# ╔═╡ e3257357-9e77-4c26-a190-042dc4aa563b
md"
The old code: the bioassay simulation and fit from the chapter 3 and 14 notebooks, written inline, with the design and the prior repeated wherever they are needed:
"

# ╔═╡ db5e016c-b1e7-4b4c-8c82-ca51a163ec4b
old_version = """
let
	rng = Xoshiro(1)
	a = 5randn(rng); b = abs(5randn(rng))
	y = rand.(rng, Binomial.(5, logistic.(a .+ b .* [-0.86, -0.3, -0.05, 0.73])))
	fit = stan(m_bio, Sample(); data = (J = 4, x = [-0.86, -0.3, -0.05, 0.73], N = fill(5, 4), y = y, sigma0 = 5.0))
	p = posterior_df(fit)
	(mean(p.a), mean(p.b))
end
""";

# ╔═╡ 6f60ebe3-298b-49b0-9e5d-a643caf8a290
md"
The new code separates the pieces: the design, a prior draw, the data model, packaging for Stan, and the summary. Each has one job and can be tested on its own, without Stan:
"

# ╔═╡ 7a35b726-dfb7-4f33-a186-f4e4dccca026
stan_bio = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
  real<lower=0> sigma0;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  a ~ normal(0, sigma0);
  b ~ normal(0, sigma0);
  y ~ binomial_logit(N, a + b * x);
}
";

# ╔═╡ 7232018e-03f7-411f-8be7-0afe04bf28a9
begin
	m_bio = StanModel("bio_15", stan_bio)
	const BIOASSAY_DOSES = [-0.86, -0.3, -0.05, 0.73]
	bioassay_design(; x = BIOASSAY_DOSES, n = fill(5, length(x))) =
		(length(x) == length(n) && all(>=(0), n)) ? (x = x, n = n) : throw(ArgumentError("x and n must have the same length and n ≥ 0"))
	draw_prior(rng; sigma0 = 5.0) = (a = sigma0 * randn(rng), b = abs(sigma0 * randn(rng)))
	death_probability(θ, x) = logistic.(θ.a .+ θ.b .* x)
	simulate_deaths(rng, θ, design) = rand.(rng, Binomial.(design.n, death_probability(θ, design.x)))
	stan_data(design, y; sigma0 = 5.0) = (J = length(design.x), x = design.x, N = design.n, y = y, sigma0 = sigma0)
	posterior_means(fit) = (p = posterior_df(fit); (a = mean(p.a), b = mean(p.b)))
	function simulate_and_fit(rng; design = bioassay_design(), sigma0 = 5.0)
		θ = draw_prior(rng; sigma0)
		y = simulate_deaths(rng, θ, design)
		(truth = θ, estimate = posterior_means(stan(m_bio, Sample(); data = stan_data(design, y; sigma0), seed = 1)))
	end
end;

# ╔═╡ 70a84259-91ec-4ef7-9da5-5d1f520fcb21
md" (b) Unit tests for the components:"

# ╔═╡ 3d0948a1-889f-4bf7-a8f6-ac0ba91c465d
run_checks([
	"design: default has 4 groups of 5" => () -> bioassay_design().n == fill(5, 4),
	"design: mismatched lengths are rejected" => () -> (try bioassay_design(; x = [0.0, 1.0], n = [5]); false catch e; e isa ArgumentError end),
	"prior: b is never negative" => () -> all(draw_prior(Xoshiro(i)).b >= 0 for i in 1:1000),
	"prior: sd of a is sigma0" => () -> (rng = Xoshiro(3); isapprox(std([draw_prior(rng; sigma0 = 2.0).a for _ in 1:20_000]), 2; rtol = 0.03)),
	"death probability: 1/2 at x = -a/b" => () -> death_probability((a = 1.0, b = 2.0), [-0.5])[1] ≈ 0.5,
	"death probability: increases with dose for b > 0" => () -> issorted(death_probability((a = 0.0, b = 3.0), sort(randn(10)))),
	"simulated deaths are within 0:n" => () -> (d = bioassay_design(); y = simulate_deaths(Xoshiro(4), (a = 0.0, b = 1.0), d); all(0 .<= y .<= d.n)),
	"simulated deaths: all die when b is huge and x > 0" => () -> simulate_deaths(Xoshiro(5), (a = 0.0, b = 1e6), bioassay_design(; x = [0.1, 0.5])) == [5, 5],
	"stan data has the fields of the Stan program" => () -> keys(stan_data(bioassay_design(), zeros(Int, 4))) == (:J, :x, :N, :y, :sigma0),
])

# ╔═╡ 1d9e6e19-b39a-40f0-987b-68ec19ef0e97
simulate_and_fit(Xoshiro(1))

# ╔═╡ e727d656-c69e-440e-a7fe-232d476cdced
md"
The old version hard-codes the doses twice, the group size and the prior scale inside expressions; a change of design means editing several lines and hoping they stay consistent. The new version has one place for each decision, names that say what each step does, and tests that run in milliseconds without Stan. `simulate_and_fit` is also exactly the generator that SBC (Chapter 14) needs.
"

# ╔═╡ 159101c6-3328-47c5-91d8-28e90c2dd7a6
md" ### Exercise 15.3: a less readable Stan program."

# ╔═╡ 08579e2b-5910-42ab-a212-17b48cd0c426
md"
The bioassay program, rewritten to be fully functional but hard to read: meaningless names, no constraints declared (the positivity of ``b`` is done with `exp` by hand, so the prior needs a Jacobian term written out), a hand-coded log density instead of `binomial_logit`, and magic numbers:
"

# ╔═╡ aa713725-933e-4259-96f1-80a347382044
stan_unreadable = "
data { int q; vector[q] w; array[q] int k; array[q] int h; real z; }
parameters { real t1; real t2; }
model {
  target += -0.5 * square(t1 / z) - 0.5 * square(exp(t2) / z) + t2;
  for (i in 1:q) target += h[i] * (t1 + exp(t2) * w[i]) - k[i] * log1p_exp(t1 + exp(t2) * w[i]);
}
generated quantities { real r = exp(t2); }
";

# ╔═╡ 70da3842-7553-444c-855d-b82d1799c5a0
let
	bio = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)
	readable = posterior_df(stan(m_bio, Sample(; num_samples = 4000); data = (J = 4, x = bio.dose, N = bio.batch_size, y = bio.deaths, sigma0 = 5.0), seed = 3))
	unreadable = posterior_df(stan(StanModel("unreadable_15", stan_unreadable), Sample(; num_samples = 4000);
		data = (q = 4, w = bio.dose, k = bio.batch_size, h = bio.deaths, z = 5.0), seed = 3))
	DataFrame(program = ["readable", "unreadable"], mean_a = [mean(readable.a), mean(unreadable.t1)], mean_b = [mean(readable.b), mean(unreadable.r)],
		sd_b = [std(readable.b), std(unreadable.r)], q95_b = [quantile(readable.b, 0.95), quantile(unreadable.r, 0.95)])
end

# ╔═╡ 9114ab7a-67f4-438b-af7e-3b518effdc07
md"
The same posterior. What was done: names (`q`, `w`, `k`, `h`, `z`, `t1`, `t2`) carry no meaning; data are declared without bounds, so wrong data are not caught when they are read; the constraint ``b > 0`` is a hand-made `exp` transform with its Jacobian (``+ t_2``) added by hand, an easy term to forget; the binomial log likelihood is written out (dropping the constant binomial coefficient, which is correct but not obvious); and the prior scale is just `z`. The readable program says all of this in its declarations and distribution names.
"

# ╔═╡ 3aaed865-e943-4859-a5c3-d7fe92b0bfc9
md" ### Exercise 15.4: pedantic mode."

# ╔═╡ 8dcbc8dc-5dfd-48b2-8b68-fe2c25410332
md"
(a) Three patterns that pedantic mode flags (the warnings below are from `stanc --warn-pedantic`, through `stanc_warnings`):

1. **A parameter without a prior, or declared but not used.** An improper flat prior is often unintended and can give an improper posterior; an unused parameter is usually a typo (for example `sigma_y` declared, `sigma` used), and it has an improper flat posterior that never converges.
2. **A uniform distribution on a parameter without matching bounds.** A `uniform(0, 10)` prior on an unconstrained parameter makes the density zero outside the interval, which the sampler meets as hard rejections; usually the bounds were forgotten in the declaration, or a soft constraint was meant.
3. **A non-linear transform of a parameter on the left of `~`.** `log(sigma) ~ normal(0, 1)` needs a Jacobian term to mean what it says; without it, the implied prior on `sigma` is not lognormal.
"

# ╔═╡ cd0be880-2b2e-476f-8e7e-64b7557d66eb
pedantic_examples = [
	"no prior, unused parameter" => "data { int N; vector[N] y; } parameters { real mu; real<lower=0> sigma; real tau; } model { y ~ normal(mu, sigma); }",
	"uniform without bounds" => "data { int N; vector[N] y; } parameters { real mu; real<lower=0> sigma; } model { mu ~ uniform(0, 10); sigma ~ normal(0, 1); y ~ normal(mu, sigma); }",
	"transform on the left of ~" => "data { int N; vector[N] y; } parameters { real<lower=0> sigma; real mu; } model { log(sigma) ~ normal(0, 1); mu ~ normal(0, 1); y ~ normal(mu, sigma); }",
	"scale parameter without lower bound" => "data { int N; vector[N] y; } parameters { real mu; real sigma; } model { mu ~ normal(0, 1); sigma ~ normal(0, 1); y ~ normal(mu, sigma); }",
	"inverse-gamma(0.001, 0.001)" => "data { int N; vector[N] y; } parameters { real mu; real<lower=0> sigma; } model { mu ~ normal(0, 1); sigma ~ inv_gamma(0.001, 0.001); y ~ normal(mu, sigma); }",
];

# ╔═╡ bd94ed2a-9da8-48e3-b5aa-879107482cc1
Base.Text(join(["== $name\n" * stanc_warnings(src) for (name, src) in pedantic_examples], "\n"))

# ╔═╡ 02a4ff66-f05b-474b-9fa4-c70bf6319612
md"
(b) A model that pedantic mode flags but that does what we want: a response that is symmetric in ``\mu``, written with an `if` on the parameter. Pedantic mode warns that control flow depends on a parameter (which can make the density discontinuous, but here both branches agree at ``\mu = 0``), and it calls the data `y` a parameter on the left of two `~` statements, which is a false positive:
"

# ╔═╡ 568210c8-e2d8-426f-a801-53d1e5cf0cbc
begin
	stan_flagged = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 1);
  sigma ~ normal(0, 1);
  if (mu > 0)
    y ~ normal(mu, sigma);
  else
    y ~ normal(-mu, sigma);
}
"
	stan_rewritten = replace(stan_flagged, "  if (mu > 0)\n    y ~ normal(mu, sigma);\n  else\n    y ~ normal(-mu, sigma);\n" => "  y ~ normal(abs(mu), sigma);\n")
	Base.Text("== flagged\n" * stanc_warnings(stan_flagged) * "\n== rewritten\n" * stanc_warnings(stan_rewritten))
end

# ╔═╡ 285ec93f-71d2-443f-91a2-5787209106f4
let
	y = 1.5 .+ randn(Xoshiro(153), 30)
	f1 = posterior_df(stan(StanModel("flagged_15", stan_flagged), Sample(); data = (N = 30, y = y), seed = 4))
	f2 = posterior_df(stan(StanModel("rewritten_15", stan_rewritten), Sample(); data = (N = 30, y = y), seed = 4))
	DataFrame(version = ["if on mu", "abs(mu)"], mean_abs_mu = [mean(abs.(f1.mu)), mean(abs.(f2.mu))],
		mean_sigma = [mean(f1.sigma), mean(f2.sigma)], fraction_mu_positive = [mean(f1.mu .> 0), mean(f2.mu .> 0)])
end

# ╔═╡ d77d1605-4e03-48bf-9b41-ec7b5bd32181
md"
The rewritten version gives the same posterior (bimodal in ``\mu``, with the same mass on each sign) and no warnings.

(c) A common error that pedantic mode does not catch: passing a variance where Stan expects a standard deviation, as in `y ~ normal(mu, sigma2)` with `sigma2` meant as a variance, or `normal(0, tau^2)` for a prior meant to have variance ``\tau^2``. Stan's normal takes the sd, R's `dnorm` too, but BUGS and JAGS use the precision, so code translated between them is prone to this. Stan cannot know what a variable means, but a parser-level check can use names: flag a variable whose name marks it as a variance or precision (`sigma2`, `sigma_sq`, `sigmasq`, `var_*`, `*_var`, `tau2`, `prec*`) or a squared expression (`^2`, `square(...)`) used as the scale argument of `normal`, `student_t`, `cauchy`, `lognormal` or `double_exponential`. The definition, as code:
"

# ╔═╡ 1a43dea3-48b7-49b0-a684-61c87a7b3e66
function check_variance_as_scale(src::AbstractString)
	dists = "normal|student_t|cauchy|lognormal|double_exponential"
	varname = raw"(?:sigma_?sq|sigma2|tau2|tau_?sq|var_\w+|\w+_var|prec\w*)"
	findings = String[]
	for m in eachmatch(Regex("\\b($dists)\\s*\\(([^;]*)\\)"), src)
		args = split(m.captures[2], ",")
		scale = strip(args[end])                       # the scale is the last argument
		if occursin(Regex("^$varname\$"), scale) || occursin(r"\^\s*2|square\(", scale)
			push!(findings, "$(m.captures[1]) has scale `$scale`, which looks like a variance or precision")
		end
	end
	isempty(findings) ? "no findings" : join(findings, "\n")
end;

# ╔═╡ 6743f93b-6f46-453d-91b4-389d67d6d470
let
	examples = [
		"variance as scale" => "parameters { real mu; real<lower=0> sigma2; } model { mu ~ normal(0, 1); sigma2 ~ normal(0, 1); y ~ normal(mu, sigma2); }",
		"squared prior scale" => "parameters { real<lower=0> tau; vector[8] theta; } model { theta ~ normal(0, tau^2); }",
		"correct code" => "parameters { real mu; real<lower=0> sigma; } model { mu ~ normal(0, 1); y ~ normal(mu, sigma); }"]
	DataFrame(example = first.(examples), stanc_pedantic = [isempty(strip(stanc_warnings("data { int N; vector[N] y; } " * s))) ? "no warnings" : "warnings" for s in last.(examples)],
		variance_check = check_variance_as_scale.(last.(examples)))
end

# ╔═╡ 175fd7ad-4c02-495d-87f8-7b2a10673216
md"
Pedantic mode is silent on all three; the name-based check flags the first two and passes the third. Like pedantic mode it can give false positives (a variable named `tau2` might be an sd), so it should warn, not fail.
"

# ╔═╡ Cell order:
# ╠═95088ca9-fc13-4088-be0d-f46182835ae9
# ╠═e31bce27-a711-4133-92b9-b17f7702ee7c
# ╠═d0909f3e-6800-4f22-92ca-8b1fc2283809
# ╟─13375661-75c8-4795-8a7d-f91891710aa9
# ╟─76e4e872-7c54-4f33-b00d-a1b2a4521eac
# ╠═b9940bb6-728c-44ce-8e3a-50d4cf3df2d7
# ╟─7fb9a608-704e-424b-97d1-e4a434fdc5de
# ╠═69ff82d6-9393-40c1-85ef-93e58f127192
# ╟─480f5ae1-5690-41e8-9924-9076b4b89828
# ╟─b40e58fb-7a1d-4a04-95ec-b178c5c322e9
# ╠═c3a6eada-ec77-4b01-9a20-fd4f73a46459
# ╠═cd9ef907-6ae1-4aa9-9981-a82c9d5723c5
# ╠═a6cac309-f0da-42b7-8ab4-e97a2412a517
# ╟─e6e288f5-99f9-416e-a63f-8bc7ba7137b6
# ╠═20c56ce7-84c6-4656-8159-7ef4a5b4d12f
# ╟─d116d2e5-3223-46a8-8110-44c08e550382
# ╟─372e315a-60ca-44c2-8ed3-ef0c61b96815
# ╟─e3257357-9e77-4c26-a190-042dc4aa563b
# ╠═db5e016c-b1e7-4b4c-8c82-ca51a163ec4b
# ╟─6f60ebe3-298b-49b0-9e5d-a643caf8a290
# ╠═7a35b726-dfb7-4f33-a186-f4e4dccca026
# ╠═7232018e-03f7-411f-8be7-0afe04bf28a9
# ╟─70a84259-91ec-4ef7-9da5-5d1f520fcb21
# ╠═3d0948a1-889f-4bf7-a8f6-ac0ba91c465d
# ╠═1d9e6e19-b39a-40f0-987b-68ec19ef0e97
# ╟─e727d656-c69e-440e-a7fe-232d476cdced
# ╟─159101c6-3328-47c5-91d8-28e90c2dd7a6
# ╟─08579e2b-5910-42ab-a212-17b48cd0c426
# ╠═aa713725-933e-4259-96f1-80a347382044
# ╠═70da3842-7553-444c-855d-b82d1799c5a0
# ╟─9114ab7a-67f4-438b-af7e-3b518effdc07
# ╟─3aaed865-e943-4859-a5c3-d7fe92b0bfc9
# ╟─8dcbc8dc-5dfd-48b2-8b68-fe2c25410332
# ╠═cd0be880-2b2e-476f-8e7e-64b7557d66eb
# ╠═bd94ed2a-9da8-48e3-b5aa-879107482cc1
# ╟─02a4ff66-f05b-474b-9fa4-c70bf6319612
# ╠═568210c8-e2d8-426f-a801-53d1e5cf0cbc
# ╠═285ec93f-71d2-443f-91a2-5787209106f4
# ╟─d77d1605-4e03-48bf-9b41-ec7b5bd32181
# ╠═1a43dea3-48b7-49b0-a684-61c87a7b3e66
# ╠═6743f93b-6f46-453d-91b4-389d67d6d470
# ╟─175fd7ad-4c02-495d-87f8-7b2a10673216
