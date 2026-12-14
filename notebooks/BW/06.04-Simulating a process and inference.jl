### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 0c227b1c-ada5-4305-b1f5-d4c511a52d5b
using Pkg

# ╔═╡ 5de751d7-ac60-42a7-814b-297ab2bce372
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 0a30ebf9-064e-45d4-a63f-a1d7bd88ff2b
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 0a489614-8b2a-48c6-bbb1-189a553b9d4a
md" ## Chapter 6.4 - Using simulations: simulating a process, data collection, and inference."

# ╔═╡ 50bb9870-a202-41bb-989a-8cc674cbc0d8
md" ##### Set page layout for notebook."

# ╔═╡ 1afd0bf3-89c4-4d1b-825b-5ee233fbfec0
notebook_layout()

# ╔═╡ b6f28347-b701-446a-8a42-762026f3627e
md"""
Section 6.4 of the book, following `misc/chapter_06/section_06_04/intro_causal.R`: midterm and final exam scores for 500 students, a treatment that adds 10 points to the final, balanced and unbalanced treatment assignment, and a linear or nonlinear relation between the two exams (Figures 6.4-6.6). The book's code uses `stan_glm`; here the same regression is a small Stan program with weak priors.

The text says the exam scores are drawn with sd 10 around the true ability, but the book's code, and the numbers in the text, use sd 5; this notebook follows the code. The code also gives the treatment preferentially to the weaker students, ``\Pr(z = 1) = \text{logit}^{-1}(-(x - 50)/10)``, as the text describes; the formula in the text is missing the minus sign.
"""

# ╔═╡ ba7bb5b9-7262-4643-a092-a0819fb843c4
begin
	rng = Xoshiro(123)
	n = 500
	true_ability = 50 .+ 20 .* randn(rng, n)
	midterm = true_ability .+ 5 .* randn(rng, n)
	final_0 = true_ability .+ 5 .* randn(rng, n)
	b_true = 20^2 / (20^2 + 5^2)
	a_true = 50 - 50 * b_true
	theta = 10
	z_randomized = rand(rng, n) .< 0.5
	z_unbalanced = rand(rng, n) .< logistic.(-(midterm .- 50) ./ 10)
	(cor_midterm_final = cor(midterm, final_0), b_true = b_true, a_true = a_true,
	 share_treated = (randomized = mean(z_randomized), unbalanced = mean(z_unbalanced)))
end

# ╔═╡ 8e8622bd-5dde-4997-b671-f686e64a3b7b
stan_regression = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] z;
  vector[N] y;
}
parameters {
  real a, b, theta;
  real<lower=0> sigma;
}
model {
  a ~ normal(50, 50);
  b ~ normal(0, 5);
  theta ~ normal(0, 50);
  sigma ~ exponential(0.05);
  y ~ normal(a + b * x + theta * z, sigma);
}
";

# ╔═╡ 12148970-df92-46c7-8ed4-5a3f411579f1
m_reg = StanModel("regression", stan_regression);

# ╔═╡ 18eab39f-086a-4653-87ae-c745a84b397f
function estimates(y, z)
	d = mean(y[z]) - mean(y[.!z])
	se = sqrt(var(y[z]) / count(z) + var(y[.!z]) / count(.!z))
	post = posterior_df(stan(m_reg, Sample(); data = (N = n, x = midterm, z = Float64.(z), y = y), seed = 1))
	(difference = d, difference_se = se, regression = mean(post.theta), regression_sd = std(post.theta))
end;

# ╔═╡ 60a245ea-3101-474e-9b23-7c9c9126c408
function exam_plot(ax, y, z; curve = x -> a_true + b_true * x)
	scatter!(ax, midterm[.!z], y[.!z]; color = :blue, markersize = 4)
	scatter!(ax, midterm[z], y[z]; color = :red, markersize = 4)
	xs = range(0, 100; length = 100)
	lines!(ax, xs, curve.(xs); color = :blue)
	lines!(ax, xs, curve.(xs) .+ theta; color = :red)
	limits!(ax, 0, 100, 0, 100)
end;

# ╔═╡ c0932bb8-6a0e-48b0-b45c-728c2e778bb7
md" #### Figure 6.4: (a) the exam scores if nobody gets the treatment; (b) balanced (randomized) treatment assignment."

# ╔═╡ ed3c4502-f99e-4508-8cd8-92057a6e133e
let
	f = Figure(; size = (900, 450))
	ax = Axis(f[1, 1]; title = "If nobody gets the treatment", xlabel = "Midterm exam score", ylabel = "Final exam score", aspect = 1)
	exam_plot(ax, final_0, falses(n))
	ax = Axis(f[1, 2]; title = "Balanced treatment assignment", xlabel = "Midterm exam score", ylabel = "Final exam score", aspect = 1)
	exam_plot(ax, final_0 .+ theta .* z_randomized, z_randomized)
	f
end

# ╔═╡ 5fbc87b6-451e-4ddf-9908-32340d47d8e4
md" #### Figure 6.5: (a) unbalanced assignment, the weaker students are more likely to be treated; (b) the exam scores."

# ╔═╡ 057e47d7-cf83-4c2c-bf31-bb2b1cab44ca
let
	f = Figure(; size = (1000, 430))
	ax = Axis(f[1, 1]; xlabel = "Pre-test score", ylabel = "Pr (z=1)", yticks = [0, 0.5, 1])
	scatter!(ax, midterm, ifelse.(z_unbalanced, 0.99, 0.01); color = :black, markersize = 4)
	xs = range(0, 100; length = 100)
	lines!(ax, xs, logistic.(-(xs .- 50) ./ 10); color = :black)
	text!(ax, 30, 0.9; text = "(assigned to treatment group, z=1)", color = :gray30)
	text!(ax, 40, 0.06; text = "(assigned to control group, z=0)", color = :gray30)
	ylims!(ax, 0, 1)
	ax = Axis(f[1, 2]; title = "Unbalanced treatment assignment", xlabel = "Midterm exam score", ylabel = "Final exam score", aspect = 1)
	exam_plot(ax, final_0 .+ theta .* z_unbalanced, z_unbalanced)
	f
end

# ╔═╡ 9b8850c1-e27e-410f-bf93-ce00bd09a212
md" #### Figure 6.6: a nonlinear relation between the exams, with balanced and unbalanced assignment."

# ╔═╡ 914c488e-78df-4c87-b986-334680fb3148
begin
	final_nl = 5 .+ 90 .* logistic.((final_0 .- 50) ./ 15)
	curve_nl(x) = 5 + 90 * logistic((a_true + b_true * x - 50) / 15)
end;

# ╔═╡ dbb0ce6d-e5c1-4b72-b3dc-b436958cd197
let
	f = Figure(; size = (900, 450))
	ax = Axis(f[1, 1]; title = "Nonlinear model, balanced assignment", xlabel = "Midterm exam score", ylabel = "Final exam score", aspect = 1)
	exam_plot(ax, final_nl .+ theta .* z_randomized, z_randomized; curve = curve_nl)
	ax = Axis(f[1, 2]; title = "Nonlinear model, unbalanced assignment", xlabel = "Midterm exam score", ylabel = "Final exam score", aspect = 1)
	exam_plot(ax, final_nl .+ theta .* z_unbalanced, z_unbalanced; curve = curve_nl)
	f
end

# ╔═╡ 8e259ff7-e826-411c-b4d6-965e5b83d4f4
md" ### The estimates of the treatment effect (true value 10)."

# ╔═╡ 56afffec-f03d-4516-975c-d00476a9779e
md"
The simple difference in means (± its standard error) and the regression on midterm score and treatment (posterior mean ± sd). The book's values for its simulated data are listed alongside.
"

# ╔═╡ 962d8771-e287-4605-8aca-1bf1216548ff
let
	scenarios = [
		("linear, balanced", final_0 .+ theta .* z_randomized, z_randomized, "10.7 ± 1.8", "9.7 ± 0.6"),
		("linear, unbalanced", final_0 .+ theta .* z_unbalanced, z_unbalanced, "-13.8 ± 1.5", "9.7 ± 0.8"),
		("nonlinear, balanced", final_nl .+ theta .* z_randomized, z_randomized, "", "10.5 ± 0.8"),
		("nonlinear, unbalanced", final_nl .+ theta .* z_unbalanced, z_unbalanced, "", "7.3 ± 0.9")]
	DataFrame(map(scenarios) do (name, y, z, book_diff, book_reg)
		e = estimates(y, z)
		(scenario = name, difference = round(e.difference; digits = 1), se = round(e.difference_se; digits = 1),
		 book_difference = book_diff, regression = round(e.regression; digits = 1), sd = round(e.regression_sd; digits = 1),
		 book_regression = book_reg)
	end)
end

# ╔═╡ 2bbb6928-7a34-4ca7-9dc0-6806affce003
md"
With balanced assignment both estimates are fine. With unbalanced assignment the raw difference is badly wrong, and the linear regression on the midterm fixes it when the relation is linear.

For the nonlinear relation with unbalanced assignment, the book's simulated dataset gives 7.3 ± 0.9, but this one gives about 9.7 ± 1.0. A single simulated dataset is one draw. Repeating the whole simulation 1000 times shows what is systematic. Least squares gives the same point estimate as the regression above, and it is fast:
"

# ╔═╡ b718a58f-7707-4f9e-9e4e-6c299143c396
function replicate_scenarios(seed)
	rng = Xoshiro(seed)
	ability = 50 .+ 20 .* randn(rng, n)
	mid = ability .+ 5 .* randn(rng, n)
	fin = ability .+ 5 .* randn(rng, n)
	zr = rand(rng, n) .< 0.5
	zu = rand(rng, n) .< logistic.(-(mid .- 50) ./ 10)
	fnl = 5 .+ 90 .* logistic.((fin .- 50) ./ 15)
	est(y, z) = ([ones(n) mid z] \ y)[3]
	[est(fin .+ theta .* zr, zr), est(fin .+ theta .* zu, zu), est(fnl .+ theta .* zr, zr), est(fnl .+ theta .* zu, zu)]
end;

# ╔═╡ 8f7f36f5-3e6b-469b-9610-bd93c14d2fb9
let
	E = reduce(hcat, replicate_scenarios.(1:1000))
	DataFrame(scenario = ["linear, balanced", "linear, unbalanced", "nonlinear, balanced", "nonlinear, unbalanced"],
		mean_regression_estimate = vec(mean(E; dims = 2)), sd_over_replications = vec(std(E; dims = 2)))
end

# ╔═╡ e7db2ec2-26c2-4379-b9b0-b9574ea18af2
md"
On average, the regression estimate is unbiased in the first three scenarios. With a nonlinear relation and unbalanced assignment it is biased toward about 8: the estimate depends on the functional form of the adjustment.
"

# ╔═╡ Cell order:
# ╠═0c227b1c-ada5-4305-b1f5-d4c511a52d5b
# ╠═5de751d7-ac60-42a7-814b-297ab2bce372
# ╠═0a30ebf9-064e-45d4-a63f-a1d7bd88ff2b
# ╟─0a489614-8b2a-48c6-bbb1-189a553b9d4a
# ╟─50bb9870-a202-41bb-989a-8cc674cbc0d8
# ╠═1afd0bf3-89c4-4d1b-825b-5ee233fbfec0
# ╟─b6f28347-b701-446a-8a42-762026f3627e
# ╠═ba7bb5b9-7262-4643-a092-a0819fb843c4
# ╠═8e8622bd-5dde-4997-b671-f686e64a3b7b
# ╠═12148970-df92-46c7-8ed4-5a3f411579f1
# ╠═18eab39f-086a-4653-87ae-c745a84b397f
# ╠═60a245ea-3101-474e-9b23-7c9c9126c408
# ╟─c0932bb8-6a0e-48b0-b45c-728c2e778bb7
# ╠═ed3c4502-f99e-4508-8cd8-92057a6e133e
# ╟─5fbc87b6-451e-4ddf-9908-32340d47d8e4
# ╠═057e47d7-cf83-4c2c-bf31-bb2b1cab44ca
# ╟─9b8850c1-e27e-410f-bf93-ce00bd09a212
# ╠═914c488e-78df-4c87-b986-334680fb3148
# ╠═dbb0ce6d-e5c1-4b72-b3dc-b436958cd197
# ╟─8e259ff7-e826-411c-b4d6-965e5b83d4f4
# ╟─56afffec-f03d-4516-975c-d00476a9779e
# ╠═962d8771-e287-4605-8aca-1bf1216548ff
# ╟─2bbb6928-7a34-4ca7-9dc0-6806affce003
# ╠═b718a58f-7707-4f9e-9e4e-6c299143c396
# ╠═8f7f36f5-3e6b-469b-9610-bd93c14d2fb9
# ╟─e7db2ec2-26c2-4379-b9b0-b9574ea18af2
