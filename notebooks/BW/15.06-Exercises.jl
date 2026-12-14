### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ cb9cb237-e4a6-4166-9310-4a57b501b39e
using Pkg

# ╔═╡ edf9dc38-b26c-41e3-b023-a63474fcb1ee
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ d9573875-386e-4db5-b471-00d2137e32d0
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 6b5722cc-843a-471f-a360-082297acc5f3
md" ## Chapter 15.6 - Statistical modeling as software development: exercises."

# ╔═╡ d3c74d43-c25b-4267-a7dc-203a5b19c0c6
md" ##### Set page layout for notebook."

# ╔═╡ 0ef69799-cafc-4107-9978-1eff636a0489
notebook_layout()

# ╔═╡ bd830f85-35d6-458b-a676-bb06f8022b40
md"""
Exercises 15.1 to 15.4: exercise 3.1 (the random allocation game) turned into a function with input checks, refactoring with unit tests, an unreadable version of a Stan program, and Stan's pedantic mode.
"""

# ╔═╡ b5b6ecef-4887-45ea-872b-f9ed2436ad05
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

# ╔═╡ d7e7be7e-c587-4c76-bb70-3479beddfbc1
md" ### Exercise 15.1: the random allocation game as a function."

# ╔═╡ 49e3c456-5d0a-470b-a443-fc431c5ad55b
md"
Exercise 3.1: ``n`` participants each roll a die in private and win a prize on 4, 5 or 6; an honest participant claims with probability 1/2, a dishonest one always. With a proportion ``p`` of honest participants, a claim has probability ``1 - p/2``; ``p \sim \text{uniform}(0, 1)``.

(a) and (b) The function checks its inputs before calling Stan and returns the posterior of ``p``:
"

# ╔═╡ 1848da8c-1d6f-4406-ad78-1f20c3bf5237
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

# ╔═╡ 4e5f0e01-ff32-4f1e-9be5-ef5369fccacc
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

# ╔═╡ b659a2ac-5ea1-4768-bb5a-9db594174b5b
DataFrame([honesty(171, 111), honesty(10, 0), honesty(10, 10), honesty(0, 0), honesty(10, 5), honesty(200, 50)])

# ╔═╡ 293d61b6-3ed0-4676-abca-afdeb9b65452
md"
The extreme cases give sensible answers: ``y = 0`` puts ``p`` near 1 (the model cannot go above 1, and the function also warns: no claims among 10 honest participants has probability 0.001), ``y = n`` pulls ``p`` toward 0 (posterior mean 0.17; ten claims are quite likely even with some honest players), and ``n = y = 0`` returns the uniform prior (mean 0.5, interval (0.05, 0.95)).
"

# ╔═╡ fa2bf6b7-07ee-46d1-a2e8-672b3ab6dca9
run_checks([
	"negative n is rejected" => () -> (try honesty(-1, 0); false catch e; e isa ArgumentError end),
	"non-integer y is rejected" => () -> (try honesty(10, 2.5); false catch e; e isa ArgumentError end),
	"y > n is rejected" => () -> (try honesty(10, 11); false catch e; e isa ArgumentError end),
	"negative y is rejected" => () -> (try honesty(10, -1); false catch e; e isa ArgumentError end),
	"n = y = 0 returns the prior" => () -> (h = honesty(0, 0); abs(h.mean - 0.5) < 0.02),
	"posterior mean decreases with y" => () -> issorted([honesty(50, y).mean for y in 25:5:50]; rev = true),
])

# ╔═╡ f531ee9b-cb02-4de5-9207-3aa312c68a27
md"
(c) ``n = 200`` and ``y = 50`` is possible under the binomial model only with a probability of about ``10^{-13}`` even if everyone is honest; the posterior simply piles up at ``p = 1``, which hides the problem. The function should not stop (a fit is still useful for debugging), but it should say loudly that the data contradict the model, as the `warning` field does. The threshold is a choice; here, a tail probability below 0.001 under the most favorable value ``p = 1``.
"

# ╔═╡ c1b63a31-acc9-41e3-8c81-a849e0187d23
md" ### Exercise 15.2: making code more modular."

# ╔═╡ f5f31033-d0ff-44b4-ba80-5f89f32cb710
md"
The old code: the bioassay simulation and fit from the chapter 3 and 14 notebooks, written inline, with the design and the prior repeated wherever they are needed:
"

# ╔═╡ ad55c305-72c7-47c5-9aac-3ffb7eb78a2e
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

# ╔═╡ ee6c0ccd-807b-4b01-89f3-d8de0c7e4fff
md"
The new code separates the pieces: the design, a prior draw, the data model, packaging for Stan, and the summary. Each has one job and can be tested on its own, without Stan:
"

# ╔═╡ a37aa269-ee4e-4778-bd10-7433c84b65a5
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

# ╔═╡ b6610fe6-6ab7-4656-9267-a955fe9a845e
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

# ╔═╡ 58775ef7-4e33-4e32-9c0d-41e4716954c8
md" (b) Unit tests for the components:"

# ╔═╡ d54f47a6-4a5b-4f0a-b61a-c9e7d91a9086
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

# ╔═╡ 3e4fb475-c0a8-4b6d-8c51-763892a77739
simulate_and_fit(Xoshiro(1))

# ╔═╡ faeb576b-e8c7-4de8-8e70-17bd8ed50f2e
md"
The old version hard-codes the doses twice, the group size and the prior scale inside expressions; a change of design means editing several lines and hoping they stay consistent. The new version has one place for each decision, names that say what each step does, and tests that run in milliseconds without Stan. `simulate_and_fit` is also exactly the generator that SBC (Chapter 14) needs.
"

# ╔═╡ 86f11de0-1efe-482d-a744-26cadf5ff9b3
md" ### Exercise 15.3: a less readable Stan program."

# ╔═╡ 7b40d3cc-9fa0-44a6-82d0-79671a580555
md"
The bioassay program, rewritten to be fully functional but hard to read: meaningless names, no constraints declared (the positivity of ``b`` is done with `exp` by hand, so the prior needs a Jacobian term written out), a hand-coded log density instead of `binomial_logit`, and magic numbers:
"

# ╔═╡ 46a19aba-b866-46b2-937f-ce96789abccc
stan_unreadable = "
data { int q; vector[q] w; array[q] int k; array[q] int h; real z; }
parameters { real t1; real t2; }
model {
  target += -0.5 * square(t1 / z) - 0.5 * square(exp(t2) / z) + t2;
  for (i in 1:q) target += h[i] * (t1 + exp(t2) * w[i]) - k[i] * log1p_exp(t1 + exp(t2) * w[i]);
}
generated quantities { real r = exp(t2); }
";

# ╔═╡ 9099a83b-2afc-48e1-9eca-8f767c2f0440
let
	bio = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)
	readable = posterior_df(stan(m_bio, Sample(; num_samples = 4000); data = (J = 4, x = bio.dose, N = bio.batch_size, y = bio.deaths, sigma0 = 5.0), seed = 3))
	unreadable = posterior_df(stan(StanModel("unreadable_15", stan_unreadable), Sample(; num_samples = 4000);
		data = (q = 4, w = bio.dose, k = bio.batch_size, h = bio.deaths, z = 5.0), seed = 3))
	DataFrame(program = ["readable", "unreadable"], mean_a = [mean(readable.a), mean(unreadable.t1)], mean_b = [mean(readable.b), mean(unreadable.r)],
		sd_b = [std(readable.b), std(unreadable.r)], q95_b = [quantile(readable.b, 0.95), quantile(unreadable.r, 0.95)])
end

# ╔═╡ e573767f-a7be-4cc6-965a-ed7a540ff2c7
md"
The same posterior. What was done: names (`q`, `w`, `k`, `h`, `z`, `t1`, `t2`) carry no meaning; data are declared without bounds, so wrong data are not caught when they are read; the constraint ``b > 0`` is a hand-made `exp` transform with its Jacobian (``+ t_2``) added by hand, an easy term to forget; the binomial log likelihood is written out (dropping the constant binomial coefficient, which is correct but not obvious); and the prior scale is just `z`. The readable program says all of this in its declarations and distribution names.
"

# ╔═╡ 37ba778a-3e56-46e5-ae83-8d7baa4b89bb
md" ### Exercise 15.4: pedantic mode."

# ╔═╡ 64d05f38-1ee3-454c-81d4-62859ecc4422
md"
(a) Three patterns that pedantic mode flags (the warnings below are from `stanc --warn-pedantic`, through `stanc_warnings`):

1. **A parameter without a prior, or declared but not used.** An improper flat prior is often unintended and can give an improper posterior; an unused parameter is usually a typo (for example `sigma_y` declared, `sigma` used), and it has an improper flat posterior that never converges.
2. **A uniform distribution on a parameter without matching bounds.** A `uniform(0, 10)` prior on an unconstrained parameter makes the density zero outside the interval, which the sampler meets as hard rejections; usually the bounds were forgotten in the declaration, or a soft constraint was meant.
3. **A non-linear transform of a parameter on the left of `~`.** `log(sigma) ~ normal(0, 1)` needs a Jacobian term to mean what it says; without it, the implied prior on `sigma` is not lognormal.
"

# ╔═╡ e11ab96b-ab09-4d57-abe6-2a149ab89157
pedantic_examples = [
	"no prior, unused parameter" => "data { int N; vector[N] y; } parameters { real mu; real<lower=0> sigma; real tau; } model { y ~ normal(mu, sigma); }",
	"uniform without bounds" => "data { int N; vector[N] y; } parameters { real mu; real<lower=0> sigma; } model { mu ~ uniform(0, 10); sigma ~ normal(0, 1); y ~ normal(mu, sigma); }",
	"transform on the left of ~" => "data { int N; vector[N] y; } parameters { real<lower=0> sigma; real mu; } model { log(sigma) ~ normal(0, 1); mu ~ normal(0, 1); y ~ normal(mu, sigma); }",
	"scale parameter without lower bound" => "data { int N; vector[N] y; } parameters { real mu; real sigma; } model { mu ~ normal(0, 1); sigma ~ normal(0, 1); y ~ normal(mu, sigma); }",
	"inverse-gamma(0.001, 0.001)" => "data { int N; vector[N] y; } parameters { real mu; real<lower=0> sigma; } model { mu ~ normal(0, 1); sigma ~ inv_gamma(0.001, 0.001); y ~ normal(mu, sigma); }",
];

# ╔═╡ 1ac77bb8-7408-4449-8109-197202d5cc21
Base.Text(join(["== $name\n" * stanc_warnings(src) for (name, src) in pedantic_examples], "\n"))

# ╔═╡ 7aa9bb1e-2763-4b8c-91b7-f6ac740ea33a
md"
(b) A model that pedantic mode flags but that does what we want: a response that is symmetric in ``\mu``, written with an `if` on the parameter. Pedantic mode warns that control flow depends on a parameter (which can make the density discontinuous, but here both branches agree at ``\mu = 0``), and it calls the data `y` a parameter on the left of two `~` statements, which is a false positive:
"

# ╔═╡ 9289cb1a-8a64-4e33-bd81-3e6f390c9359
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

# ╔═╡ 0f06a403-4d17-4892-a00b-618ff9c284ce
let
	y = 1.5 .+ randn(Xoshiro(153), 30)
	f1 = posterior_df(stan(StanModel("flagged_15", stan_flagged), Sample(); data = (N = 30, y = y), seed = 4))
	f2 = posterior_df(stan(StanModel("rewritten_15", stan_rewritten), Sample(); data = (N = 30, y = y), seed = 4))
	DataFrame(version = ["if on mu", "abs(mu)"], mean_abs_mu = [mean(abs.(f1.mu)), mean(abs.(f2.mu))],
		mean_sigma = [mean(f1.sigma), mean(f2.sigma)], fraction_mu_positive = [mean(f1.mu .> 0), mean(f2.mu .> 0)])
end

# ╔═╡ ee663f28-552b-461e-834d-250d9da8bce8
md"
The rewritten version gives the same posterior (bimodal in ``\mu``, with the same mass on each sign) and no warnings.

(c) A common error that pedantic mode does not catch: passing a variance where Stan expects a standard deviation, as in `y ~ normal(mu, sigma2)` with `sigma2` meant as a variance, or `normal(0, tau^2)` for a prior meant to have variance ``\tau^2``. Stan's normal takes the sd, R's `dnorm` too, but BUGS and JAGS use the precision, so code translated between them is prone to this. Stan cannot know what a variable means, but a parser-level check can use names: flag a variable whose name marks it as a variance or precision (`sigma2`, `sigma_sq`, `sigmasq`, `var_*`, `*_var`, `tau2`, `prec*`) or a squared expression (`^2`, `square(...)`) used as the scale argument of `normal`, `student_t`, `cauchy`, `lognormal` or `double_exponential`. The definition, as code:
"

# ╔═╡ cbb6bfb5-29b5-4195-96e4-3beed47826ea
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

# ╔═╡ 331f421d-f696-43ed-aa55-0592e7272988
let
	examples = [
		"variance as scale" => "parameters { real mu; real<lower=0> sigma2; } model { mu ~ normal(0, 1); sigma2 ~ normal(0, 1); y ~ normal(mu, sigma2); }",
		"squared prior scale" => "parameters { real<lower=0> tau; vector[8] theta; } model { theta ~ normal(0, tau^2); }",
		"correct code" => "parameters { real mu; real<lower=0> sigma; } model { mu ~ normal(0, 1); y ~ normal(mu, sigma); }"]
	DataFrame(example = first.(examples), stanc_pedantic = [isempty(strip(stanc_warnings("data { int N; vector[N] y; } " * s))) ? "no warnings" : "warnings" for s in last.(examples)],
		variance_check = check_variance_as_scale.(last.(examples)))
end

# ╔═╡ bb9d669f-6794-4497-89a9-e1f12d68417b
md"
Pedantic mode is silent on all three; the name-based check flags the first two and passes the third. Like pedantic mode it can give false positives (a variable named `tau2` might be an sd), so it should warn, not fail.
"

# ╔═╡ Cell order:
# ╠═cb9cb237-e4a6-4166-9310-4a57b501b39e
# ╠═edf9dc38-b26c-41e3-b023-a63474fcb1ee
# ╠═d9573875-386e-4db5-b471-00d2137e32d0
# ╟─6b5722cc-843a-471f-a360-082297acc5f3
# ╟─d3c74d43-c25b-4267-a7dc-203a5b19c0c6
# ╠═0ef69799-cafc-4107-9978-1eff636a0489
# ╟─bd830f85-35d6-458b-a676-bb06f8022b40
# ╠═b5b6ecef-4887-45ea-872b-f9ed2436ad05
# ╟─d7e7be7e-c587-4c76-bb70-3479beddfbc1
# ╟─49e3c456-5d0a-470b-a443-fc431c5ad55b
# ╠═1848da8c-1d6f-4406-ad78-1f20c3bf5237
# ╠═4e5f0e01-ff32-4f1e-9be5-ef5369fccacc
# ╠═b659a2ac-5ea1-4768-bb5a-9db594174b5b
# ╟─293d61b6-3ed0-4676-abca-afdeb9b65452
# ╠═fa2bf6b7-07ee-46d1-a2e8-672b3ab6dca9
# ╟─f531ee9b-cb02-4de5-9207-3aa312c68a27
# ╟─c1b63a31-acc9-41e3-8c81-a849e0187d23
# ╟─f5f31033-d0ff-44b4-ba80-5f89f32cb710
# ╠═ad55c305-72c7-47c5-9aac-3ffb7eb78a2e
# ╟─ee6c0ccd-807b-4b01-89f3-d8de0c7e4fff
# ╠═a37aa269-ee4e-4778-bd10-7433c84b65a5
# ╠═b6610fe6-6ab7-4656-9267-a955fe9a845e
# ╟─58775ef7-4e33-4e32-9c0d-41e4716954c8
# ╠═d54f47a6-4a5b-4f0a-b61a-c9e7d91a9086
# ╠═3e4fb475-c0a8-4b6d-8c51-763892a77739
# ╟─faeb576b-e8c7-4de8-8e70-17bd8ed50f2e
# ╟─86f11de0-1efe-482d-a744-26cadf5ff9b3
# ╟─7b40d3cc-9fa0-44a6-82d0-79671a580555
# ╠═46a19aba-b866-46b2-937f-ce96789abccc
# ╠═9099a83b-2afc-48e1-9eca-8f767c2f0440
# ╟─e573767f-a7be-4cc6-965a-ed7a540ff2c7
# ╟─37ba778a-3e56-46e5-ae83-8d7baa4b89bb
# ╟─64d05f38-1ee3-454c-81d4-62859ecc4422
# ╠═e11ab96b-ab09-4d57-abe6-2a149ab89157
# ╠═1ac77bb8-7408-4449-8109-197202d5cc21
# ╟─7aa9bb1e-2763-4b8c-91b7-f6ac740ea33a
# ╠═9289cb1a-8a64-4e33-bd81-3e6f390c9359
# ╠═0f06a403-4d17-4892-a00b-618ff9c284ce
# ╟─ee663f28-552b-461e-834d-250d9da8bce8
# ╠═cbb6bfb5-29b5-4195-96e4-3beed47826ea
# ╠═331f421d-f696-43ed-aa55-0592e7272988
# ╟─bb9d669f-6794-4497-89a9-e1f12d68417b
