### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 9995ca73-d7b0-40ff-a976-975b5906cd38
using Pkg

# ╔═╡ 58afc342-6dd9-466d-b234-9437007bd7c4
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ a753164d-4ad2-4544-b188-b664200926f0
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 09bb8abf-51c2-4a11-a59d-d5e9c6771f53
md" ## Chapter 4 - Introduction to workflow: Modeling performance on a multiple choice exam."

# ╔═╡ c7b6cc31-b94e-4a4a-b6d5-c2270a5b55f8
md" ##### Set page layout for notebook."

# ╔═╡ d171c597-088a-4a16-abf8-d947381475a3
notebook_layout()

# ╔═╡ 5b7e6ac9-fec5-4ac2-875f-30f0e9f771a4
md"
This notebook follows Chapter 4 and the case study `multiple_choice/multiple_choice.R` of the book, with its Stan programs. The data are the answers of 32 students to a 24-question multiple-choice exam (4 options per question). The goal is to check that each question discriminates between weaker and stronger students. The simulation experiment of Section 4.4 is not in the book's code; it is written here from the description in the text.
"

# ╔═╡ 1d95effe-753b-4388-aafd-d7c5825aa38d
md" ### The data."

# ╔═╡ 2e1074bd-e69c-4b8e-b1bf-009a173606d3
begin
	responses = CSV.read(bw_datadir("multiple_choice", "final_exam_responses.csv"), DataFrame)
	answers_0 = CSV.read(bw_datadir("multiple_choice", "final_exam_answers.csv"), DataFrame)
	J, K = size(responses)          # students, items
end

# ╔═╡ 13666d7f-e889-4d5b-8a51-fdf37444ad2f
score_correct(answers) = Int.(Matrix(responses) .== Matrix(answers));

# ╔═╡ b7694398-91a5-46f8-b017-07985a6039f1
begin
	correct_0 = score_correct(answers_0)
	score_0 = vec(sum(correct_0; dims = 2))
	(score_range = extrema(score_0), mean_score = mean(score_0),
	 correct_per_item = sort(vec(sum(correct_0; dims = 1))))
end

# ╔═╡ 101c04e2-60c0-402b-9570-ffa9d8111699
md"
Some helpers used throughout: a jittered score to avoid overplotting, the standardized score ``x^{\text{adj}} = (x - m)/s``, and the items in order of their number of correct answers (hardest first), labeled A to X by their position on the exam.
"

# ╔═╡ 78946e53-fbda-4556-a0db-1f2abdfb55e6
begin
	Random.seed!(123)
	jitter = 0.6 .* rand(J) .- 0.3
	standardize(x) = (x .- mean(x)) ./ std(x)
	item_order(correct) = sortperm(vec(sum(correct; dims = 1)))
	item_letter = string.('A':'X')
end;

# ╔═╡ f85c9a7d-5122-475b-8e70-6bdc6ec95c61
function curve_grid(title, xlab, xvar, ys, curves, labels; guess = 0.0, ndraws = 50,
		xrange = (minimum(xvar) - 0.3, maximum(xvar) + 0.3))
	# curves[k] = (a = draws, b = draws, a_hat, b_hat) for panel k, in plotting order
	f = Figure(; size = (1200, 800))
	Label(f[0, 1:6], title; fontsize = 18)
	xs = range(xrange...; length = 60)
	g(η) = guess + (1 - guess) * logistic(η)
	for (p, c) in enumerate(curves)
		row, col = fldmod1(p, 6)
		ax = Axis(f[row, col]; title = labels[p], titlesize = 12,
			xlabel = row == 4 ? xlab : "", ylabel = col == 1 ? "Pr (correct answer)" : "",
			yticks = [0, 0.5, 1], xticklabelsvisible = row == 4, yticklabelsvisible = col == 1)
		ylims!(ax, 0, 1)
		for s in round.(Int, range(1, length(c.a); length = ndraws))
			lines!(ax, xs, g.(c.a[s] .+ c.b[s] .* xs); color = (:red, 0.25), linewidth = 0.5)
		end
		lines!(ax, xs, g.(c.a_hat .+ c.b_hat .* xs); color = :blue, linewidth = 2)
		scatter!(ax, xvar, 0.5 .+ 0.96 .* (ys[p] .- 0.5); color = :black, markersize = 4)
	end
	f
end;

# ╔═╡ bf9bfe97-4d0e-4f66-a44d-5934a30e33d2
md" ### 4.1 Fitting a simple model to data."

# ╔═╡ 418c63e9-a625-4f0c-8e9e-5f447a861ee5
md"
A logistic regression for each question: ``y_j = 1`` if student ``j`` answered the question correctly, and the predictor ``x_j`` is the student's total score on the exam.
"

# ╔═╡ 95ef5378-c73d-49a9-ab06-71968539aedf
stan_logit_0 = "
data {
  int J;
  array[J] int<lower=0, upper=1> y;
  vector[J] x;
}
parameters {
  real a, b;
}
model {
  y ~ bernoulli_logit(a + b*x);
}
";

# ╔═╡ b22d9b41-494e-4afe-92c2-57912cdd535d
m_logit_0 = StanModel("logit_0", stan_logit_0);

# ╔═╡ 54978262-08cb-46d3-a4da-743bd2a66d91
begin
	fit_A0 = stan(m_logit_0, Sample(); data = (J = J, x = Float64.(score_0), y = correct_0[:, 1]), seed = 1)
	fit_summary(fit_A0, [:a, :b])
end

# ╔═╡ 67fff4fa-07b7-48d6-96c2-cfbfd1334c4a
function fit_figure(post, title, xlab, xvar, y; guess = 0.0)
	a_hat, b_hat = median(post.a), median(post.b)
	g(η) = guess + (1 - guess) * logistic(η)
	f = Figure(; size = (1000, 400))
	Label(f[0, 1:2], title; fontsize = 16)
	ax = Axis(f[1, 1]; xlabel = "a", ylabel = "b")
	scatter!(ax, post.a, post.b; color = (:red, 0.3), markersize = 3)
	scatter!(ax, [a_hat], [b_hat]; color = :blue, markersize = 10)
	ax = Axis(f[1, 2]; xlabel = xlab, ylabel = "Pr (correct answer)")
	xs = range(minimum(xvar) - 1, maximum(xvar) + 1; length = 100)
	for s in round.(Int, range(1, nrow(post); length = 100))
		lines!(ax, xs, g.(post.a[s] .+ post.b[s] .* xs); color = (:red, 0.3), linewidth = 0.5)
	end
	lines!(ax, xs, g.(a_hat .+ b_hat .* xs); color = :blue, linewidth = 2)
	scatter!(ax, xvar, 0.5 .+ 0.98 .* (y .- 0.5); color = :black, markersize = 6)
	text!(ax, mean(xvar), g(a_hat + b_hat * mean(xvar)) - 0.2;
		text = "y = invlogit($(round(a_hat; digits = 1)) + $(round(b_hat; digits = 1)) x)", color = :blue)
	f
end;

# ╔═╡ d7352793-0d9f-4c79-8dd8-604b30d865e1
md" #### Figure 4.2: fit to item A."

# ╔═╡ 80c3ea21-e0ed-41f4-973e-1ab50cc6b0f8
fit_figure(posterior_df(fit_A0), "Fit to item A on exam", "Score on exam", score_0 .+ jitter, correct_0[:, 1])

# ╔═╡ a3bb2914-427c-4b7e-94de-b7831fb4a2e8
md"
The book reports ``y = \text{logit}^{-1}(-11.3 + 0.8 x)``. Now the same model for every question. For questions that all students answered correctly the posterior is improper: the intercept can be arbitrarily large. The sampler drifts off, which shows in ``\widehat{R}`` and the effective sample sizes:
"

# ╔═╡ 521ae6c2-5aed-4ad8-b60d-7322bbe61743
flat_fits = let
	rows = map(1:K) do k
		fit = stan(m_logit_0, Sample(); data = (J = J, x = Float64.(score_0), y = correct_0[:, k]),
			seed = k, throw_on_error = false)
		ok = success(fit)
		s = ok ? fit_summary(fit, [:a, :b]) : nothing
		(item = item_letter[k], n_correct = sum(correct_0[:, k]), sampled = ok,
		 a_median = ok ? s[1, "50%"] : missing,
		 max_R_hat = ok ? maximum(s.R_hat) : missing,
		 min_ESS_bulk = ok ? minimum(s.ESS_bulk) : missing,
		 fit = fit)
	end
	sort(DataFrame(rows), [:sampled, :n_correct])
end;

# ╔═╡ 26e77cd2-94f1-4922-ac77-7fe2e27a29de
select(flat_fits, Not(:fit))

# ╔═╡ d0c90418-2815-4010-821a-8cccfaa7d0b9
md"
For the items that all 32 students answered correctly, CmdStan stops during warmup. The end of its log for one of them:
"

# ╔═╡ 66f1a418-8fdc-4094-8921-5bba3775d3f2
let
	fit = flat_fits.fit[findfirst(!, flat_fits.sampled)]
	Base.Text(last(filter(!isempty, readlines(fit.log_files[1]))))
end

# ╔═╡ 4309beaf-8a5e-46ec-bee5-7ecc26423ccd
md" ### 4.2 Expanding the model."

# ╔═╡ c4cad1f2-e61b-4853-b9f8-b044830cace3
md"
With the standardized score as predictor, ``a`` is the logit of the probability that an average student answers correctly, and ``b`` the difference in that logit between a student one standard deviation above average and an average student. The weakly informative priors ``a, b \sim \text{normal}(0, 5)`` translate to probabilities between about 0.007 and 0.993:
"

# ╔═╡ fa8241a1-0f0c-439e-be8d-1f2df7ec3fdd
(logistic(-5), logistic(5))

# ╔═╡ 50aee6db-4655-418b-ab03-16d8d7003b63
stan_logit_prior = "
data {
  int J;
  array[J] int<lower=0, upper=1> y;
  vector[J] x;
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
}
transformed data {
  vector[J] x_adj = (x - mean(x))/sd(x);
}
parameters {
  real a, b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ bernoulli_logit(a + b*x_adj);
}
";

# ╔═╡ 0d081de2-1d28-473c-8396-46ec236d41d2
begin
	m_logit_prior = StanModel("logit_prior", stan_logit_prior)
	prior_5 = (mu_a = 0.0, sigma_a = 5.0, mu_b = 0.0, sigma_b = 5.0)
	fit_A1 = stan(m_logit_prior, Sample();
		data = merge((J = J, x = Float64.(score_0), y = correct_0[:, 1]), prior_5), seed = 1)
	fit_summary(fit_A1, [:a, :b])
end

# ╔═╡ 3c69d95a-6d7b-4754-940d-ef6f5854efff
md" #### Figure 4.3: item A with the rescaled predictor and weakly informative prior."

# ╔═╡ 4d877354-68c3-465e-be98-9ac0879ee9ca
fit_figure(posterior_df(fit_A1), "Fit to item A: rescaled predictor and weakly informative prior",
	"Standardized exam score", standardize(score_0) .+ jitter ./ std(score_0), correct_0[:, 1])

# ╔═╡ 691c3507-6f4e-4d0f-8f73-8e40c1121e4f
md"
The book reports ``y = \text{logit}^{-1}(1.7 + 1.8 x)``. The function below fits a single-item model to each question and collects the draws for the grid of curves.
"

# ╔═╡ d12ad1e8-e045-467d-8011-2175a62a4e5a
function fit_items(model, correct, score, prior; guess = 0.0)
	order = item_order(correct)
	map(order) do k
		fit = stan(model, Sample(); data = merge((J = J, x = Float64.(score), y = correct[:, k]), prior), seed = k)
		post = posterior_df(fit)
		(k = k, a = post.a, b = post.b, a_hat = median(post.a), b_hat = median(post.b))
	end
end;

# ╔═╡ af6cd3fc-622f-407f-845b-beda421585cf
md" #### Figure 4.4: all 24 items, hardest first."

# ╔═╡ bde171c7-111e-4b32-947b-77752fc83ddf
items_0 = fit_items(m_logit_prior, correct_0, score_0, prior_5);

# ╔═╡ 824bbe44-900a-4594-9a6a-edfee0aefe3b
curve_grid("Rescaled predictor and weakly informative prior", "Standardized exam score",
	standardize(score_0) .+ jitter ./ std(score_0), [correct_0[:, c.k] for c in items_0],
	items_0, ["item " * item_letter[c.k] for c in items_0])

# ╔═╡ a358201b-9cc2-4c25-aad6-c693dc85ba56
DataFrame(item = [item_letter[c.k] for c in items_0], b_median = [c.b_hat for c in items_0],
	pr_b_negative = [mean(c.b .< 0) for c in items_0])

# ╔═╡ 1572727c-a61d-4970-8300-1a91d64edcaa
md"
Items N (negative discrimination) and E and R (about zero discrimination) look suspicious. Checking the exam showed three errors in the answer key: items E, N and Q.
"

# ╔═╡ 8b31a5a8-aaf5-40e8-ba9a-26639a07fc60
md" #### Fixing the data problem."

# ╔═╡ 3e1f63cb-85a9-44e8-994f-7d1bc1a423d5
begin
	answers = copy(answers_0)
	answers[1, [5, 14, 17]] .= ["d", "d", "c"]
	correct = score_correct(answers)
	score = vec(sum(correct; dims = 2))
	x_adj_jitt = standardize(score) .+ jitter ./ std(score)
	item_id = invperm(item_order(correct))      # items renumbered by number of correct answers
end;

# ╔═╡ 0b64e533-21a3-4959-bc26-25918c064e5c
md" #### Figure 4.5: refit after fixing the answer key; items renumbered from hardest to easiest."

# ╔═╡ f10300bf-3560-4784-aa87-0c92adac9916
items_1 = fit_items(m_logit_prior, correct, score, prior_5);

# ╔═╡ 23af35a0-e03e-4478-b14b-75df3338475a
curve_grid("After fixing the data problem", "Standardized exam score", x_adj_jitt,
	[correct[:, c.k] for c in items_1], items_1, ["item $(item_id[c.k])" for c in items_1])

# ╔═╡ 2d8acc1a-54c7-4d81-a213-07e749b378d8
md" #### Adding a model component for guessing."

# ╔═╡ 5e7035fb-09b0-42fc-a73b-f2231ff7f98a
md"
With four options, guessing gives a 25% chance of a correct answer, so the curve is bounded between 0.25 and 1:
"

# ╔═╡ 92b2cd3e-241b-4297-bd78-475689f53201
stan_logit_guessing = "
data {
  int J;
  array[J] int<lower=0, upper=1> y;
  vector[J] x;
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
}
transformed data {
  vector[J] x_adj = (x - mean(x))/sd(x);
}
parameters {
  real a, b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ bernoulli(0.25 + 0.75*inv_logit(a + b*x_adj));
}
";

# ╔═╡ ad00c536-dbbf-42a1-8db8-90ccaff9d3db
begin
	m_logit_guessing = StanModel("logit_guessing", stan_logit_guessing)
	items_2 = fit_items(m_logit_guessing, correct, score, prior_5)
end;

# ╔═╡ 9b6a589e-8a91-4914-bbe8-ed6349baa19f
md" #### Figure 4.6: guessing model fitted to each item."

# ╔═╡ eaa2fe0d-ac26-4a03-8bac-3d289832196b
curve_grid("Probabilities constrained to range from 0.25 to 1", "Standardized exam score", x_adj_jitt,
	[correct[:, c.k] for c in items_2], items_2, ["item $(item_id[c.k])" for c in items_2]; guess = 0.25)

# ╔═╡ 8a8deea0-84b6-4a06-acac-2b8cfe9ad8d2
md"
Several items now have a high posterior probability of negative discrimination: with only 32 students, the correct answers on a question could just possibly come from guessing alone.
"

# ╔═╡ d130d62d-5ddb-4afd-91c8-aad139adc2ad
DataFrame(item = [item_id[c.k] for c in items_2], pr_b_negative = [mean(c.b .< 0) for c in items_2])

# ╔═╡ f323bafc-4a39-48b3-8f27-697563afd240
md" #### Hierarchical modeling: allowing the parameters to vary."

# ╔═╡ 730006bc-5609-41b6-8aa1-b64759fc472c
md"
``a_k \sim \text{normal}(\mu_a, \sigma_a)`` and ``b_k \sim \text{normal}(\mu_b, \sigma_b)``, with ``\mu_a, \mu_b \sim \text{normal}(0, 5)`` and ``\sigma_a, \sigma_b \sim \text{exponential}(1/5)`` (mean 5). The data now go in long format: one row per answer, with the student and item of the answer.
"

# ╔═╡ 6c6e87e3-c768-4269-a4cf-f01175c87c10
longdata = (N = J * K, J = J, K = K,
	student = repeat(1:J; inner = K), item = repeat(1:K; outer = J),
	y = vec(permutedims(correct)), x = Float64.(score));

# ╔═╡ d55b8506-7ca0-42bf-93bf-80041e38ae98
stan_logit_guessing_multilevel = "
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  vector[J] x;
  real mu_mu_a, mu_mu_b;
  real<lower=0> sigma_mu_a, sigma_mu_b, mu_sigma_a, mu_sigma_b;
}
transformed data {
  vector[J] x_adj = (x - mean(x))/sd(x);
}
parameters {
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
  vector<offset=mu_a, multiplier=sigma_a>[K] a;
  vector<offset=mu_b, multiplier=sigma_b>[K] b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  mu_a ~ normal(mu_mu_a, sigma_mu_a);
  mu_b ~ normal(mu_mu_b, sigma_mu_b);
  sigma_a ~ exponential(1/mu_sigma_a);
  sigma_b ~ exponential(1/mu_sigma_b);
  y ~ bernoulli(0.25 + 0.75*inv_logit(a[item] + b[item] .* x_adj[student]));
}
";

# ╔═╡ dd4acb09-82a0-4eef-bcaf-34a9553362c7
begin
	m_multilevel = StanModel("logit_guessing_multilevel", stan_logit_guessing_multilevel)
	fit_ml = stan(m_multilevel, Sample(); seed = 1,
		data = merge(longdata, (mu_mu_a = 0.0, sigma_mu_a = 5.0, mu_mu_b = 0.0, sigma_mu_b = 5.0,
			mu_sigma_a = 5.0, mu_sigma_b = 5.0)))
	fit_summary(fit_ml, [:mu_a, :sigma_a, :mu_b, :sigma_b])
end

# ╔═╡ 8517cf1a-cd3b-4db9-be4e-2d7232e18c1b
md"
The book reports means of 0.84 (``\mu_a``), 1.66 (``\sigma_a``), 1.09 (``\mu_b``) and 0.25 (``\sigma_b``).
"

# ╔═╡ 71cfe581-dfad-407d-9731-afcfc0ef0d42
function items_from_multilevel(post, correct)
	map(item_order(correct)) do k
		a, b = post[:, "a.$k"], post[:, "b.$k"]
		(k = k, a = a, b = b, a_hat = median(a), b_hat = median(b))
	end
end;

# ╔═╡ 743e0175-a210-4a31-a56d-0997e94c6623
md" #### Figure 4.7: the multilevel model, partially pooling across the 24 questions."

# ╔═╡ e3a14a4b-bed7-45b4-95ee-98800a7450c4
begin
	post_ml = posterior_df(fit_ml)
	items_ml = items_from_multilevel(post_ml, correct)
	curve_grid("Multilevel model, partially pooling across the 24 exam questions", "Standardized exam score",
		x_adj_jitt, [correct[:, c.k] for c in items_ml], items_ml, ["item $(item_id[c.k])" for c in items_ml];
		guess = 0.25)
end

# ╔═╡ 42bca227-9176-4e27-924f-9d135a8df09a
md" #### Understanding the fitted model."

# ╔═╡ ed380945-24e7-4d7d-80db-9e92831d76bf
md"
With the posterior medians of the hyperparameters, the probabilities of knowing the answer (``\text{logit}^{-1}``) and of answering correctly (``0.25 + 0.75 \, \text{logit}^{-1}``) for an average student and item, for an easy and a hard item, and for a weak and a strong student:
"

# ╔═╡ 9d5394b1-f22b-4f5e-8e59-96fb7b18e1e6
let
	μa, σa, μb = median(post_ml.mu_a), median(post_ml.sigma_a), median(post_ml.mu_b)
	cases = ["average student, average item" => μa,
		"average student, hard item (μa - σa)" => μa - σa, "average student, easy item (μa + σa)" => μa + σa,
		"weak student (-1 sd), average item" => μa - μb, "strong student (+1 sd), average item" => μa + μb]
	DataFrame(case = first.(cases), logit = last.(cases),
		pr_knows = logistic.(last.(cases)), pr_correct = 0.25 .+ 0.75 .* logistic.(last.(cases)))
end

# ╔═╡ abed65c1-8b20-434d-ae6f-c046004bd494
function coef_plot(post, correct, item_id; xname = "a", yname = "b", title = "")
	m(v) = [median(post[:, "$v.$k"]) for k in 1:K]
	s(v) = [mad(post[:, "$v.$k"]) for k in 1:K]
	x, y, sx, sy = m(xname), m(yname), s(xname), s(yname)
	f = Figure(; size = (650, 500))
	ax = Axis(f[1, 1]; xlabel = xname, ylabel = yname, title)
	for k in 1:K
		lines!(ax, [x[k] - sx[k], x[k] + sx[k]], [y[k], y[k]]; color = (:red, 0.6), linewidth = 0.7)
		lines!(ax, [x[k], x[k]], [y[k] - sy[k], y[k] + sy[k]]; color = (:red, 0.6), linewidth = 0.7)
	end
	text!(ax, x, y; text = string.(item_id), color = :blue, align = (:center, :center))
	f
end;

# ╔═╡ ab03d61c-3069-44e4-a2bd-a5faa19c6326
md" #### Figure 4.8: posterior medians ± mad sd of ``(a_k, b_k)``."

# ╔═╡ 7b34835f-541c-4cf1-9a8e-1029aab5a056
coef_plot(post_ml, correct, item_id)

# ╔═╡ 3c23078c-db70-4635-8ddc-955596aa5cc6
md" #### Expanding the model by allowing correlations."

# ╔═╡ 898e2680-2541-4aee-8498-b3843b60210a
md"
A bivariate normal for ``(a_k, b_k)`` with an LKJ(1) prior on the correlation matrix, here in the Cholesky parameterization. As in the book's code, the hyperprior scales are 5 for ``a`` and 10 for ``b``.
"

# ╔═╡ ad80d63a-023d-4364-8bfa-038bd5e106f0
stan_bivariate_cholesky = "
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  vector[J] x;
  vector[2] mu_mu_ab;
  vector<lower=0>[2] sigma_mu_ab, mu_sigma_ab;
}
transformed data {
  vector[J] x_adj = (x - mean(x))/sd(x);
}
parameters {
  vector[2] mu_ab;
  vector<lower=0>[2] sigma_ab;
  array[K] vector[2] e_ab;
  cholesky_factor_corr[2] L_ab;
}
transformed parameters {
  vector[K] a;
  vector[K] b;
  for (k in 1:K) {
    a[k] = mu_ab[1] + sigma_ab[1] * e_ab[k][1]; 
    b[k] = mu_ab[2] + sigma_ab[2] * e_ab[k][2];
  }
}
model {
  e_ab ~ multi_normal_cholesky([0,0], L_ab);
  mu_ab ~ normal(mu_mu_ab, sigma_mu_ab);
  sigma_ab ~ exponential(1/mu_sigma_ab);
  L_ab ~ lkj_corr_cholesky(1);
  y ~ bernoulli(0.25 + 0.75*inv_logit(a[item] + b[item] .* x_adj[student]));
}
generated quantities {
  corr_matrix[2] Omega_ab = multiply_lower_tri_self_transpose(L_ab);
}
";

# ╔═╡ 408d0aa8-12de-4b82-b5cf-d46394d9eb82
begin
	m_bivariate = StanModel("logit_guessing_multilevel_bivariate_cholesky", stan_bivariate_cholesky)
	fit_bv = stan(m_bivariate, Sample(); seed = 1,
		data = merge(longdata, (mu_mu_ab = [0.0, 0.0], sigma_mu_ab = [5.0, 10.0], mu_sigma_ab = [5.0, 10.0])))
	fit_summary(fit_bv, [:mu_ab, :sigma_ab, Symbol("Omega_ab[2,1]")])
end

# ╔═╡ 171c7f91-6299-4598-8e12-5f3138038a7d
md" #### Figure 4.9: posterior medians ± mad sd of ``(a_k, b_k)`` with a bivariate normal model."

# ╔═╡ 83c52175-bb7d-4f3b-bf7b-3568ea0c39f4
coef_plot(posterior_df(fit_bv), correct, item_id)

# ╔═╡ 5dc245b6-9568-4009-b298-d8d7a0885f0f
md" ### 4.3 Starting over with a fully generative model."

# ╔═╡ 8cf8d09c-b290-4983-bf37-8ddefa59c062
md"
The models above predict each answer from the total score, which itself depends on the answers. The item-response model replaces the score by a latent ability ``\alpha_j`` per student and a difficulty ``\beta_k`` per item:

``\Pr(y_i = 1) = 0.25 + 0.75 \, \text{logit}^{-1}(\alpha_{j[i]} - \beta_{k[i]})``,

with ``\alpha_j \sim \text{normal}(0, \sigma_\alpha)`` (the mean of 0 identifies the model), ``\beta_k \sim \text{normal}(\mu_\beta, \sigma_\beta)``, ``\mu_\beta \sim \text{normal}(0, 5)`` and ``\sigma_\alpha, \sigma_\beta \sim \text{exponential}(1/5)``.
"

# ╔═╡ e9a33e3c-a0f0-4a87-b0a3-568ccb65d262
stan_irt_guessing = "
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  real mu_mu_beta;
  real<lower=0> sigma_mu_beta, mu_sigma_alpha, mu_sigma_beta;
}
parameters {
  real mu_beta;
  real<lower=0> sigma_alpha, sigma_beta;
  vector<offset=0, multiplier=sigma_alpha>[J] alpha;
  vector<offset=mu_beta, multiplier=sigma_beta>[K] beta;
}
model {
  alpha ~ normal(0, sigma_alpha);
  beta ~ normal(mu_beta, sigma_beta);
  mu_beta ~ normal(mu_mu_beta, sigma_mu_beta);
  sigma_alpha ~ exponential(1/mu_sigma_alpha);
  sigma_beta ~ exponential(1/mu_sigma_beta);
  y ~ bernoulli(0.25 + 0.75*inv_logit(alpha[student] - beta[item]));
}
";

# ╔═╡ 1baaeb23-58de-4628-844d-f2a24a47f2be
irt_prior = (mu_mu_beta = 0.0, sigma_mu_beta = 5.0, mu_sigma_alpha = 5.0, mu_sigma_beta = 5.0);

# ╔═╡ af260d17-afa1-433a-9bf5-4e677722ecbf
begin
	m_irt = StanModel("irt_guessing", stan_irt_guessing)
	fit_irt = stan(m_irt, Sample(); data = merge(longdata, irt_prior), seed = 1)
	fit_summary(fit_irt, [:mu_beta, :sigma_alpha, :sigma_beta])
end

# ╔═╡ 6b2e2ad9-e796-4653-9968-cac22ba880e7
function irt_grid(post, correct, item_id, title; has_gamma = false, ndraws = 50)
	α = [median(post[:, "alpha.$j"]) for j in 1:size(correct, 1)]
	xr = extrema(α)
	xs = range(xr[1] - 0.5, xr[2] + 0.5; length = 60)
	f = Figure(; size = (1200, 800))
	Label(f[0, 1:6], title; fontsize = 18)
	for (p, k) in enumerate(item_order(correct))
		row, col = fldmod1(p, 6)
		β = post[:, "beta.$k"]
		γ = has_gamma ? post[:, "gamma.$k"] : ones(nrow(post))
		ax = Axis(f[row, col]; title = "item $(item_id[k])", titlesize = 12,
			xlabel = row == 4 ? "Estimated student ability" : "", ylabel = col == 1 ? "Pr (correct answer)" : "",
			yticks = [0, 0.5, 1], xticklabelsvisible = row == 4, yticklabelsvisible = col == 1)
		ylims!(ax, 0, 1)
		for s in round.(Int, range(1, nrow(post); length = ndraws))
			lines!(ax, xs, 0.25 .+ 0.75 .* logistic.(γ[s] .* (xs .- β[s])); color = (:red, 0.25), linewidth = 0.5)
		end
		lines!(ax, xs, 0.25 .+ 0.75 .* logistic.(median(γ) .* (xs .- median(β))); color = :blue, linewidth = 2)
		scatter!(ax, α, 0.5 .+ 0.96 .* (correct[:, k] .- 0.5); color = :black, markersize = 4)
	end
	f
end;

# ╔═╡ bdd8f72a-7553-40ea-9ba4-319aaddb1618
md" #### Figure 4.10: the item-response model."

# ╔═╡ ecb2bced-affa-42ef-86e4-0bff5e9e91e0
irt_grid(posterior_df(fit_irt), correct, item_id, "Item-response model")

# ╔═╡ 060fba7b-df4f-45bf-bfdd-0f9d6267e3f7
md" #### Expanding the model by adding discrimination parameters."

# ╔═╡ 04b6aa9e-9be6-4cfd-867f-f13f6a9e1540
md"
``\Pr(y_i = 1) = 0.25 + 0.75 \, \text{logit}^{-1}(\gamma_{k[i]} (\alpha_{j[i]} - \beta_{k[i]}))``, with ``\gamma_k \sim \text{normal}(1, \sigma_\gamma)`` and ``\sigma_\gamma \sim \text{exponential}(1/0.5)``. Fixing the mean of the ``\gamma``'s at 1 removes the multiplicative aliasing, and the normal distribution still allows negative discrimination. As in the book's code, the chains start from random values in ``(-0.1, 0.1)`` on the unconstrained scale (`init = 0.1`).
"

# ╔═╡ 067d14bb-f506-431f-a0d6-09ae3e4cbeeb
stan_irt_discrimination = "
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  real mu_mu_beta;
  real<lower=0> sigma_mu_beta, mu_sigma_alpha, mu_sigma_beta, mu_sigma_gamma;
}
parameters {
  real mu_beta;
  real<lower=0> sigma_alpha, sigma_beta, sigma_gamma;
  vector<offset=0, multiplier=sigma_alpha>[J] alpha;
  vector<offset=mu_beta, multiplier=sigma_beta>[K] beta;
  vector<offset=1, multiplier=sigma_gamma>[K] gamma;
}
model {
  alpha ~ normal(0, sigma_alpha);
  beta ~ normal(mu_beta, sigma_beta);
  gamma ~ normal(1, sigma_gamma);
  mu_beta ~ normal(mu_mu_beta, sigma_mu_beta);
  sigma_alpha ~ exponential(1/mu_sigma_alpha);
  sigma_beta ~ exponential(1/mu_sigma_beta);
  sigma_gamma ~ exponential(1/mu_sigma_gamma);
  y ~ bernoulli(0.25 + 0.75*inv_logit(gamma[item] .* (alpha[student] - beta[item])));
}
";

# ╔═╡ f5451cea-69c1-48c3-ab5f-561e602a18a4
begin
	m_irt_d = StanModel("irt_guessing_discrimination", stan_irt_discrimination)
	irt_d_prior = merge(irt_prior, (mu_sigma_gamma = 0.5,))
	fit_irt_d = stan(m_irt_d, Sample(); data = merge(longdata, irt_d_prior), init = 0.1, seed = 1)
	fit_summary(fit_irt_d, [:mu_beta, :sigma_alpha, :sigma_beta, :sigma_gamma])
end

# ╔═╡ ec1d882e-b857-49fb-a176-2f47d6c3b427
sampler_diagnostics(fit_irt_d)

# ╔═╡ 559a1ad5-3c0a-47b8-93ee-855171f659f6
md"
A few divergent transitions (here 4 of 4000) are a warning that the sampler had trouble in part of the posterior; Chapter 12 discusses what to do about them. The book gives posterior medians of -0.82 (``\mu_\beta``), 0.82 (``\sigma_\alpha``) and 1.56 (``\sigma_\beta``), and ``\sigma_\gamma`` about 0.3: the discriminations mostly fall between 0.7 and 1.3.
"

# ╔═╡ 76db23d7-c713-4ae7-9e04-da56014c8bed
post_irt_d = posterior_df(fit_irt_d);

# ╔═╡ 5279c353-73bb-41e7-ad55-632be5630343
md" #### Figure 4.11: the item-response model with discrimination parameters."

# ╔═╡ b71afc69-de11-4e05-b74b-13f044a88c94
irt_grid(post_irt_d, correct, item_id, "Item-response model with discrimination parameters"; has_gamma = true)

# ╔═╡ d5e213ab-2839-4bac-8cdc-2e7bd8dd0844
md" #### Figure 4.12: abilities and difficulties (left), difficulty and discrimination (right)."

# ╔═╡ 70937da6-3540-4a77-ad8e-db609804c018
md"
Left: each marginal posterior approximated by a normal distribution with the posterior median and mad sd, abilities ``\alpha_j`` above and difficulties ``\beta_k`` (mirrored) below.
"

# ╔═╡ 6e378f1e-079b-480c-9138-8d3589989d01
let
	m(v, n) = [median(post_irt_d[:, "$v.$i"]) for i in 1:n]
	s(v, n) = [mad(post_irt_d[:, "$v.$i"]) for i in 1:n]
	αh, αs, βh, βs = m("alpha", J), s("alpha", J), m("beta", K), s("beta", K)
	xs = range(minimum([αh .- 3αs; βh .- 3βs]), maximum([αh .+ 3αs; βh .+ 3βs]); length = 300)
	f = Figure(; size = (1200, 450))
	ax = Axis(f[1, 1]; xlabel = "Posterior distributions for student abilities (above) and item difficulties (below)")
	hideydecorations!(ax)
	for j in 1:J
		lines!(ax, xs, pdf.(Normal(αh[j], αs[j]), xs); color = (:red, 0.6), linewidth = 0.8)
	end
	for k in 1:K
		lines!(ax, xs, -pdf.(Normal(βh[k], βs[k]), xs); color = (:red, 0.6), linewidth = 0.8)
	end
	coef_plot_ax = Axis(f[1, 2]; xlabel = "β_k", ylabel = "γ_k")
	γh, γs = m("gamma", K), s("gamma", K)
	for k in 1:K
		lines!(coef_plot_ax, [βh[k] - βs[k], βh[k] + βs[k]], [γh[k], γh[k]]; color = (:red, 0.6), linewidth = 0.7)
		lines!(coef_plot_ax, [βh[k], βh[k]], [γh[k] - γs[k], γh[k] + γs[k]]; color = (:red, 0.6), linewidth = 0.7)
	end
	text!(coef_plot_ax, βh, γh; text = string.(item_id), color = :blue, align = (:center, :center))
	f
end

# ╔═╡ 2ee7807c-72f6-4f23-a414-4c955cc6c62f
md" ### 4.4 Performing a simulation experiment to understand the model."

# ╔═╡ 4f320c78-7c77-4172-9c50-320de1635e74
md"
Can the model find items with low or negative discrimination? Simulate a fake exam from the model, with ``\mu_\beta = -0.82``, ``\sigma_\alpha = 0.82`` and ``\sigma_\beta = 1.56`` (the posterior medians in the book) and ``\sigma_\gamma = 0.5``, so that a few items have discrimination near zero; then fit the model and compare the inferences with the true values.
"

# ╔═╡ c1665ee8-5c40-4555-95dd-d3965fdc5485
function simulate_exam(J, K; mu_beta = -0.82, sigma_alpha = 0.82, sigma_beta = 1.56, sigma_gamma = 0.5, seed = 1)
	rng = Xoshiro(seed)
	α = sigma_alpha .* randn(rng, J)
	β = mu_beta .+ sigma_beta .* randn(rng, K)
	γ = 1 .+ sigma_gamma .* randn(rng, K)
	student, item = repeat(1:J; inner = K), repeat(1:K; outer = J)
	p = 0.25 .+ 0.75 .* logistic.(γ[item] .* (α[student] .- β[item]))
	y = Int.(rand(rng, J * K) .< p)
	(data = (N = J * K, J = J, K = K, student = student, item = item, y = y),
	 truth = (alpha = α, beta = β, gamma = γ))
end;

# ╔═╡ 977b91d6-8fc5-49a3-997c-d495219b891b
function calibration(fit, truth)
	post = posterior_df(fit)
	rows = []
	for v in (:alpha, :beta, :gamma), (i, t) in enumerate(getproperty(truth, v))
		d = post[:, "$v.$i"]
		q = quantile(d, [0.025, 0.25, 0.5, 0.75, 0.975])
		push!(rows, (variable = string(v), index = i, truth = t, median = q[3],
			q025 = q[1], q25 = q[2], q75 = q[4], q975 = q[5]))
	end
	DataFrame(rows)
end;

# ╔═╡ fc4b9875-2a9f-4ca3-9045-65368cf48542
function calibration_plot(cal, title)
	f = Figure(; size = (1200, 420))
	Label(f[0, 1:3], title; fontsize = 16)
	for (i, v) in enumerate(["alpha", "beta", "gamma"])
		d = cal[cal.variable .== v, :]
		ax = Axis(f[1, i]; title = "Calibration plot of $v", xlabel = "Posterior inference", ylabel = "True value")
		for r in eachrow(d)
			lines!(ax, [r.q025, r.q975], [r.truth, r.truth]; color = (:red, 0.4), linewidth = 0.8)
			lines!(ax, [r.q25, r.q75], [r.truth, r.truth]; color = :red, linewidth = 2.5)
		end
		scatter!(ax, d.median, d.truth; color = :black, markersize = 5)
		lo, hi = extrema([d.q025; d.q975; d.truth])
		lines!(ax, [lo, hi], [lo, hi]; color = :grey, linestyle = :dash)
	end
	f
end;

# ╔═╡ 82adc77a-d83d-4964-b54d-487a02f32d2c
coverage(cal) = combine(groupby(cal, :variable),
	[:truth, :q25, :q75] => ((t, l, u) -> mean(l .<= t .<= u)) => :covered_50,
	[:truth, :q025, :q975] => ((t, l, u) -> mean(l .<= t .<= u)) => :covered_95,
	[:truth, :median] => ((t, m) -> cor(t, m)) => :cor_truth_median);

# ╔═╡ 64ed543e-6127-46bb-b3e7-dd4dc2696d2b
md" #### Fit to a simulated exam with 32 students."

# ╔═╡ 07af78d2-8e37-4794-b03c-d43edaa96a86
begin
	sim32 = simulate_exam(32, 24; seed = 4)
	fit_sim32 = stan(m_irt_d, Sample(); data = merge(sim32.data, irt_d_prior), init = 0.1, seed = 4)
	fit_summary(fit_sim32, [:mu_beta, :sigma_alpha, :sigma_beta, :sigma_gamma])
end

# ╔═╡ 13154e9b-7883-48f4-8c77-d302be1ed232
sim_truth = (mu_beta = -0.82, sigma_alpha = 0.82, sigma_beta = 1.56, sigma_gamma = 0.5);

# ╔═╡ 33f752f2-f6f6-4b40-9b36-7d8b7c83db81
let
	p = posterior_df(fit_sim32)
	DataFrame(variable = collect(string.(keys(sim_truth))), truth = collect(sim_truth),
		q05 = [quantile(p[:, string(k)], 0.05) for k in keys(sim_truth)],
		q95 = [quantile(p[:, string(k)], 0.95) for k in keys(sim_truth)],
		realized = [missing, std(sim32.truth.alpha), std(sim32.truth.beta), std(sim32.truth.gamma)])
end

# ╔═╡ eeac9c50-9a9c-4f97-8b11-009625afcbda
md"
In the book's simulated exam all four 90% intervals contained the true values. In this one the intervals for ``\sigma_\alpha`` and ``\sigma_\beta`` lie above them; the 32 simulated abilities happen to vary more than their population (the `realized` column). A single simulated dataset is one draw: a 90% interval should miss the true value one time in ten. Repeating the experiment shows whether that is what happens:
"

# ╔═╡ a32150e6-0150-46a8-b7d5-2184b7d6f825
hyper_coverage = let
	rows = map(11:30) do seed
		sim = simulate_exam(32, 24; seed)
		p = posterior_df(stan(m_irt_d, Sample(); data = merge(sim.data, irt_d_prior), init = 0.1, seed))
		NamedTuple(k => quantile(p[:, string(k)], 0.05) <= t <= quantile(p[:, string(k)], 0.95)
			for (k, t) in pairs(sim_truth))
	end
	combine(DataFrame(rows), All() .=> mean; renamecols = false)
end

# ╔═╡ 7668161f-fb89-4811-b5f0-e50294adaa25
md"
Over 20 simulated exams the 90% intervals contain the true values close to 90% of the time. Chapter 14 makes this kind of check systematic (simulation-based calibration).
"

# ╔═╡ 5480287c-2b7d-495b-b8e8-d0e0ce7fbcaa
md" #### Figure 4.13: the fitted curves for the simulated exam."

# ╔═╡ 1e563868-dc08-4713-a6e6-f312da584251
let
	c = reshape(sim32.data.y, 24, 32)'
	ids = invperm(item_order(c))
	irt_grid(posterior_df(fit_sim32), c, ids, "Item-response model with discrimination parameters fit to simulated data"; has_gamma = true)
end

# ╔═╡ 65e25a5e-d85e-4f9c-baed-8075edeb6ff5
md" #### Figure 4.14: the simulated true values against the posterior medians and their 50% and 95% intervals."

# ╔═╡ 12c44f72-ae69-4299-a777-b39c41a85916
cal32 = calibration(fit_sim32, sim32.truth);

# ╔═╡ 1942778d-7422-4657-a3e8-6c88748341fe
calibration_plot(cal32, "Simulated exam with 32 students")

# ╔═╡ 657fd786-3b26-451e-a328-6e79cced4071
coverage(cal32)

# ╔═╡ 19211b08-e9ff-4f7c-990e-a9a1c6e10ce9
md"
The model separates the items by difficulty well, the students by ability less so, and the discriminations only weakly: the estimates fall in a narrower range than the true values, because with sparse data they are pulled toward their population means.
"

# ╔═╡ 1810eff8-0809-4572-a4ca-b88d948853fb
md" #### Figure 4.15: the same with 100 students."

# ╔═╡ c27c8879-09a4-4441-b26a-e8ca6b59b9b0
begin
	sim100 = simulate_exam(100, 24; seed = 4)
	fit_sim100 = stan(m_irt_d, Sample(); data = merge(sim100.data, irt_d_prior), init = 0.1, seed = 4)
	cal100 = calibration(fit_sim100, sim100.truth)
	calibration_plot(cal100, "Simulated exam with 100 students")
end

# ╔═╡ e656f545-0431-4c93-85dd-ea0040b489c1
coverage(cal100)

# ╔═╡ 1fb66038-7d5b-47bd-b7b5-4152ada55b17
md" ### 4.5 Breaking the model."

# ╔═╡ af4ddc1c-173b-4a46-a759-ebcb1d40c998
md"
The guessing model ``\Pr(y = 1) = 0.25 + 0.75 \, \text{logit}^{-1}(a + b x)`` for a single item, fit to 32 simulated students with scores uniform between 10 and 20 and true values ``a = -6``, ``b = 0.4`` (a student with score 15 is equally likely to know the answer as not), with very weak normal(0, 1000) priors and the uncentered score:
"

# ╔═╡ d0008ac4-3522-45bb-b8a5-31ed7dd01b5b
stan_logit_guessing_uncentered = "
data {
  int J;
  array[J] int<lower=0, upper=1> y;
  vector[J] x;
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
}
parameters {
  real a, b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ bernoulli(0.25 + 0.75*inv_logit(a + b*x));
}
";

# ╔═╡ f0cfee81-e885-48ee-a1c2-5c443efff5c5
begin
	rng_break = Xoshiro(123)
	x_break = 10 .+ 10 .* rand(rng_break, 32)
	y_break = Int.(rand(rng_break, 32) .< 0.25 .+ 0.75 .* logistic.(-6 .+ 0.4 .* x_break))
	break_data = (J = 32, x = x_break, y = y_break, mu_a = 0.0, sigma_a = 1000.0, mu_b = 0.0, sigma_b = 1000.0)
	m_uncentered = StanModel("logit_guessing_uncentered", stan_logit_guessing_uncentered)
	fit_break = stan(m_uncentered, Sample(); data = break_data, seed = 123)
	fit_summary(fit_break, [:lp__, :a, :b])
end

# ╔═╡ d7cf85b2-0475-4c6e-a190-0adb7cd8439c
md"
In the book the chains do not mix (``\widehat{R}`` of 1.15, effective sample sizes below 50) and the intervals for ``a`` and ``b`` are absurdly wide. The details differ for other simulated datasets; here the chains mix, but the intervals are just as absurd (even the sign of ``b`` is wrong) and more than half of the transitions are divergent:
"

# ╔═╡ 20753dd2-4a91-4cf4-82bb-b47d373b90f6
sampler_diagnostics(fit_break)

# ╔═╡ b551dc23-699b-4e6c-adad-eedc02fefa65
md" #### Figure 4.16: the simulated data, the true curve (black) and 20 posterior draws (red)."

# ╔═╡ 9ab64609-0191-40ee-99bc-0b0a2ad20e30
let
	post = posterior_df(fit_break)
	xs = range(10, 20; length = 200)
	f = Figure(; size = (700, 450))
	ax = Axis(f[1, 1]; xlabel = "Exam score", ylabel = "Pr (correct answer)")
	ylims!(ax, 0, 1)
	for s in round.(Int, range(1, nrow(post); length = 20))
		lines!(ax, xs, 0.25 .+ 0.75 .* logistic.(post.a[s] .+ post.b[s] .* xs); color = (:red, 0.6), linewidth = 0.8)
	end
	lines!(ax, xs, 0.25 .+ 0.75 .* logistic.(-6 .+ 0.4 .* xs); color = :black, linewidth = 2)
	scatter!(ax, x_break, 0.5 .+ 0.985 .* (y_break .- 0.5); color = :black, markersize = 6)
	f
end

# ╔═╡ 08012281-fd98-4593-860f-f1bcdf604661
md"
Several posterior curves are nearly step functions: pure guessing below some score and certain knowledge above it. The likelihood does not go to zero as the parameters go to infinity, so with a flat or very weak prior the posterior is (nearly) improper. The multilevel model fit to all 24 items at once was stable, because the other items rule out such extreme values.
"

# ╔═╡ b7708442-85d2-43f6-baa5-5247dfbdfe96
md" ### Exercise 4.2: a larger variation in discrimination, ``\sigma_\gamma = 1``."

# ╔═╡ d4cfb12d-6a85-4e4c-9bb6-52e6957017cd
begin
	sim_g1 = simulate_exam(32, 24; sigma_gamma = 1.0, seed = 5)
	fit_g1 = stan(m_irt_d, Sample(); data = merge(sim_g1.data, irt_d_prior), init = 0.1, seed = 5)
	cal_g1 = calibration(fit_g1, sim_g1.truth)
	calibration_plot(cal_g1, "Simulated exam with 32 students and σ_γ = 1")
end

# ╔═╡ b391d430-0419-4bab-9e52-c01bac8c8394
let
	g = cal_g1[cal_g1.variable .== "gamma", :]
	(true_gammas_below_0_3 = count(<(0.3), g.truth), coverage = coverage(cal_g1),
	 sigma_gamma = fit_summary(fit_g1, [:sigma_gamma])[1, ["Mean", "5%", "95%"]])
end

# ╔═╡ Cell order:
# ╠═9995ca73-d7b0-40ff-a976-975b5906cd38
# ╠═58afc342-6dd9-466d-b234-9437007bd7c4
# ╠═a753164d-4ad2-4544-b188-b664200926f0
# ╟─09bb8abf-51c2-4a11-a59d-d5e9c6771f53
# ╟─c7b6cc31-b94e-4a4a-b6d5-c2270a5b55f8
# ╠═d171c597-088a-4a16-abf8-d947381475a3
# ╟─5b7e6ac9-fec5-4ac2-875f-30f0e9f771a4
# ╟─1d95effe-753b-4388-aafd-d7c5825aa38d
# ╠═2e1074bd-e69c-4b8e-b1bf-009a173606d3
# ╠═13666d7f-e889-4d5b-8a51-fdf37444ad2f
# ╠═b7694398-91a5-46f8-b017-07985a6039f1
# ╟─101c04e2-60c0-402b-9570-ffa9d8111699
# ╠═78946e53-fbda-4556-a0db-1f2abdfb55e6
# ╠═f85c9a7d-5122-475b-8e70-6bdc6ec95c61
# ╟─bf9bfe97-4d0e-4f66-a44d-5934a30e33d2
# ╟─418c63e9-a625-4f0c-8e9e-5f447a861ee5
# ╠═95ef5378-c73d-49a9-ab06-71968539aedf
# ╠═b22d9b41-494e-4afe-92c2-57912cdd535d
# ╠═54978262-08cb-46d3-a4da-743bd2a66d91
# ╠═67fff4fa-07b7-48d6-96c2-cfbfd1334c4a
# ╟─d7352793-0d9f-4c79-8dd8-604b30d865e1
# ╠═80c3ea21-e0ed-41f4-973e-1ab50cc6b0f8
# ╟─a3bb2914-427c-4b7e-94de-b7831fb4a2e8
# ╠═521ae6c2-5aed-4ad8-b60d-7322bbe61743
# ╠═26e77cd2-94f1-4922-ac77-7fe2e27a29de
# ╟─d0c90418-2815-4010-821a-8cccfaa7d0b9
# ╠═66f1a418-8fdc-4094-8921-5bba3775d3f2
# ╟─4309beaf-8a5e-46ec-bee5-7ecc26423ccd
# ╟─c4cad1f2-e61b-4853-b9f8-b044830cace3
# ╠═fa8241a1-0f0c-439e-be8d-1f2df7ec3fdd
# ╠═50aee6db-4655-418b-ab03-16d8d7003b63
# ╠═0d081de2-1d28-473c-8396-46ec236d41d2
# ╟─3c69d95a-6d7b-4754-940d-ef6f5854efff
# ╠═4d877354-68c3-465e-be98-9ac0879ee9ca
# ╟─691c3507-6f4e-4d0f-8f73-8e40c1121e4f
# ╠═d12ad1e8-e045-467d-8011-2175a62a4e5a
# ╟─af6cd3fc-622f-407f-845b-beda421585cf
# ╠═bde171c7-111e-4b32-947b-77752fc83ddf
# ╠═824bbe44-900a-4594-9a6a-edfee0aefe3b
# ╠═a358201b-9cc2-4c25-aad6-c693dc85ba56
# ╟─1572727c-a61d-4970-8300-1a91d64edcaa
# ╟─8b31a5a8-aaf5-40e8-ba9a-26639a07fc60
# ╠═3e1f63cb-85a9-44e8-994f-7d1bc1a423d5
# ╟─0b64e533-21a3-4959-bc26-25918c064e5c
# ╠═f10300bf-3560-4784-aa87-0c92adac9916
# ╠═23af35a0-e03e-4478-b14b-75df3338475a
# ╟─2d8acc1a-54c7-4d81-a213-07e749b378d8
# ╟─5e7035fb-09b0-42fc-a73b-f2231ff7f98a
# ╠═92b2cd3e-241b-4297-bd78-475689f53201
# ╠═ad00c536-dbbf-42a1-8db8-90ccaff9d3db
# ╟─9b6a589e-8a91-4914-bbe8-ed6349baa19f
# ╠═eaa2fe0d-ac26-4a03-8bac-3d289832196b
# ╟─8a8deea0-84b6-4a06-acac-2b8cfe9ad8d2
# ╠═d130d62d-5ddb-4afd-91c8-aad139adc2ad
# ╟─f323bafc-4a39-48b3-8f27-697563afd240
# ╟─730006bc-5609-41b6-8aa1-b64759fc472c
# ╠═6c6e87e3-c768-4269-a4cf-f01175c87c10
# ╠═d55b8506-7ca0-42bf-93bf-80041e38ae98
# ╠═dd4acb09-82a0-4eef-bcaf-34a9553362c7
# ╟─8517cf1a-cd3b-4db9-be4e-2d7232e18c1b
# ╠═71cfe581-dfad-407d-9731-afcfc0ef0d42
# ╟─743e0175-a210-4a31-a56d-0997e94c6623
# ╠═e3a14a4b-bed7-45b4-95ee-98800a7450c4
# ╟─42bca227-9176-4e27-924f-9d135a8df09a
# ╟─ed380945-24e7-4d7d-80db-9e92831d76bf
# ╠═9d5394b1-f22b-4f5e-8e59-96fb7b18e1e6
# ╠═abed65c1-8b20-434d-ae6f-c046004bd494
# ╟─ab03d61c-3069-44e4-a2bd-a5faa19c6326
# ╠═7b34835f-541c-4cf1-9a8e-1029aab5a056
# ╟─3c23078c-db70-4635-8ddc-955596aa5cc6
# ╟─898e2680-2541-4aee-8498-b3843b60210a
# ╠═ad80d63a-023d-4364-8bfa-038bd5e106f0
# ╠═408d0aa8-12de-4b82-b5cf-d46394d9eb82
# ╟─171c7f91-6299-4598-8e12-5f3138038a7d
# ╠═83c52175-bb7d-4f3b-bf7b-3568ea0c39f4
# ╟─5dc245b6-9568-4009-b298-d8d7a0885f0f
# ╟─8cf8d09c-b290-4983-bf37-8ddefa59c062
# ╠═e9a33e3c-a0f0-4a87-b0a3-568ccb65d262
# ╠═1baaeb23-58de-4628-844d-f2a24a47f2be
# ╠═af260d17-afa1-433a-9bf5-4e677722ecbf
# ╠═6b2e2ad9-e796-4653-9968-cac22ba880e7
# ╟─bdd8f72a-7553-40ea-9ba4-319aaddb1618
# ╠═ecb2bced-affa-42ef-86e4-0bff5e9e91e0
# ╟─060fba7b-df4f-45bf-bfdd-0f9d6267e3f7
# ╟─04b6aa9e-9be6-4cfd-867f-f13f6a9e1540
# ╠═067d14bb-f506-431f-a0d6-09ae3e4cbeeb
# ╠═f5451cea-69c1-48c3-ab5f-561e602a18a4
# ╠═ec1d882e-b857-49fb-a176-2f47d6c3b427
# ╟─559a1ad5-3c0a-47b8-93ee-855171f659f6
# ╠═76db23d7-c713-4ae7-9e04-da56014c8bed
# ╟─5279c353-73bb-41e7-ad55-632be5630343
# ╠═b71afc69-de11-4e05-b74b-13f044a88c94
# ╟─d5e213ab-2839-4bac-8cdc-2e7bd8dd0844
# ╟─70937da6-3540-4a77-ad8e-db609804c018
# ╠═6e378f1e-079b-480c-9138-8d3589989d01
# ╟─2ee7807c-72f6-4f23-a414-4c955cc6c62f
# ╟─4f320c78-7c77-4172-9c50-320de1635e74
# ╠═c1665ee8-5c40-4555-95dd-d3965fdc5485
# ╠═977b91d6-8fc5-49a3-997c-d495219b891b
# ╠═fc4b9875-2a9f-4ca3-9045-65368cf48542
# ╠═82adc77a-d83d-4964-b54d-487a02f32d2c
# ╟─64ed543e-6127-46bb-b3e7-dd4dc2696d2b
# ╠═07af78d2-8e37-4794-b03c-d43edaa96a86
# ╠═13154e9b-7883-48f4-8c77-d302be1ed232
# ╠═33f752f2-f6f6-4b40-9b36-7d8b7c83db81
# ╟─eeac9c50-9a9c-4f97-8b11-009625afcbda
# ╠═a32150e6-0150-46a8-b7d5-2184b7d6f825
# ╟─7668161f-fb89-4811-b5f0-e50294adaa25
# ╟─5480287c-2b7d-495b-b8e8-d0e0ce7fbcaa
# ╠═1e563868-dc08-4713-a6e6-f312da584251
# ╟─65e25a5e-d85e-4f9c-baed-8075edeb6ff5
# ╠═12c44f72-ae69-4299-a777-b39c41a85916
# ╠═1942778d-7422-4657-a3e8-6c88748341fe
# ╠═657fd786-3b26-451e-a328-6e79cced4071
# ╟─19211b08-e9ff-4f7c-990e-a9a1c6e10ce9
# ╟─1810eff8-0809-4572-a4ca-b88d948853fb
# ╠═c27c8879-09a4-4441-b26a-e8ca6b59b9b0
# ╠═e656f545-0431-4c93-85dd-ea0040b489c1
# ╟─1fb66038-7d5b-47bd-b7b5-4152ada55b17
# ╟─af4ddc1c-173b-4a46-a759-ebcb1d40c998
# ╠═d0008ac4-3522-45bb-b8a5-31ed7dd01b5b
# ╠═f0cfee81-e885-48ee-a1c2-5c443efff5c5
# ╟─d7cf85b2-0475-4c6e-a190-0adb7cd8439c
# ╠═20753dd2-4a91-4cf4-82bb-b47d373b90f6
# ╟─b551dc23-699b-4e6c-adad-eedc02fefa65
# ╠═9ab64609-0191-40ee-99bc-0b0a2ad20e30
# ╟─08012281-fd98-4593-860f-f1bcdf604661
# ╟─b7708442-85d2-43f6-baa5-5247dfbdfe96
# ╠═d4cfb12d-6a85-4e4c-9bb6-52e6957017cd
# ╠═b391d430-0419-4bab-9e52-c01bac8c8394
