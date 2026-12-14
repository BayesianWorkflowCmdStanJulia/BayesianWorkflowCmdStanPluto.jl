### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 1ba20125-1f7f-4907-ab8b-640bce0159ff
using Pkg

# ╔═╡ b69e118b-b9b0-421e-8fbb-9a31f9aa93d0
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 57f72e2b-1a5d-4b4d-98ad-efcc70d65112
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 9f4495bd-03e9-476d-be97-2adf263a6682
md" ## Chapter 25.1-25.3 - Model building and expansion, golf putting: logistic regression, a model from first principles, and new data."

# ╔═╡ 53c8560d-3a83-4425-ae2a-2ea7b41d8b03
md" ##### Set page layout for notebook."

# ╔═╡ 45ce81d2-99f6-4c06-bf8a-611408a32577
notebook_layout()

# ╔═╡ 54d14a42-e5f0-4d48-bb08-13264bb253df
md"""
Sections 25.1-25.3 of the book (`golf/golf.R` and the Stan programs in `golf`): the success rate of putts of professional golfers as a function of the distance from the hole, modeled with a logistic regression and with a one-parameter model based on the geometry of the shot, then checked against newer and much larger data.
"""

# ╔═╡ c1f6dfb1-5969-4540-bf86-d10a44677136
begin
	read_golf(file) = CSV.read(bw_datadir("golf", file), DataFrame; header = 3, delim = ' ', ignorerepeated = true)
	golf = read_golf("golf_data.txt")
	golf_new = read_golf("golf_data_new.txt")
	r, R = (1.68 / 2) / 12, (4.25 / 2) / 12     # radii of ball and hole in feet
	golf_data = (J = nrow(golf), x = Float64.(golf.x), n = golf.n, y = golf.y, r = r, R = R)
	golf_new_data = (J = nrow(golf_new), x = golf_new.x, n = golf_new.n, y = golf_new.y, r = r, R = R,
		overshot = 1.0, distance_tolerance = 3.0)
	(old = nrow(golf), new = nrow(golf_new), new_putts = sum(golf_new.n))
end

# ╔═╡ c8d4cdfc-6972-4e59-9160-e2531e97caba
begin
	gsummary(fit, vars) = filter(r -> r.name in vars, fit_summary(fit))[:, [:name, :Mean, :StdDev, :R_hat, :ESS_bulk]]
	p_angle(x, sigma_angle) = 2 * cdf(Normal(), asin((R - r) / x) / sigma_angle) - 1
	p_distance(x, sigma_distance, tol, over) =
		cdf(Normal(), (tol - over) / ((x + over) * sigma_distance)) - cdf(Normal(), -over / ((x + over) * sigma_distance))
	# data with ± 1 se bars
	function golf_points!(ax, d; color = :black)
		p = d.y ./ d.n
		rangebars!(ax, d.x, p .- sqrt.(p .* (1 .- p) ./ d.n), p .+ sqrt.(p .* (1 .- p) ./ d.n); color)
		scatter!(ax, d.x, p; color, markersize = 6)
		ax
	end
	golf_axis(f; title = "", xmax = 21) = Axis(f; title, xlabel = "Distance from hole (feet)", ylabel = "Probability of success",
		limits = ((0, xmax), (0, 1.02)))
	# fitted curve of the angle-and-distance model at the posterior means
	function fit_curve!(ax, post; xmax = 82, tol = nothing, over = nothing, color = :red)
		sa, sd = mean(post.sigma_angle), mean(post.sigma_distance)
		t = tol === nothing ? ("distance_tolerance" in names(post) ? mean(post.distance_tolerance) : 3.0) : tol
		o = over === nothing ? ("overshot" in names(post) ? mean(post.overshot) : 1.0) : over
		xg = range(R - r + 0.01, xmax; length = 500)
		lines!(ax, [0; R - r; xg], [1; 1; p_angle.(xg, sa) .* p_distance.(xg, sd, t, o)]; color)
		ax
	end
	function residuals!(ax, post)
		res = [mean(post[:, "residual.$j"]) for j in 1:nrow(golf_new)]
		hlines!(ax, 0; color = :grey)
		scatter!(ax, golf_new.x, res; color = :black, markersize = 6)
		ax
	end
	function fit_and_residuals(post, title = "Checking model fit")
		f = Figure(; size = (1000, 400))
		ax = golf_axis(f[1, 1]; title, xmax = 82)
		fit_curve!(ax, post)
		golf_points!(ax, golf_new_data)
		residuals!(Axis(f[1, 2]; title = "Residuals from fitted model", xlabel = "Distance from hole (feet)", ylabel = "y/n - fitted E(y/n)"), post)
		f
	end
end;

# ╔═╡ 9b0614d1-6b34-4880-b8b6-3e5c4119bb79
md" #### Figure 25.1: success rates of putts (Berry 1996), with ± 1 standard error bars and the counts."

# ╔═╡ 3e0b8715-c6cb-41ae-a345-122822a56633
let f = Figure(; size = (650, 450))
	ax = golf_axis(f[1, 1]; title = "Data on putts in pro golf")
	golf_points!(ax, golf_data)
	text!(ax, golf.x, golf.y ./ golf.n; text = ["$(golf.y[j])/$(golf.n[j])" for j in 1:nrow(golf)], fontsize = 9, offset = (4, 4))
	f
end

# ╔═╡ 43857dcf-e3f7-48e2-806e-a29e37c085ac
md"
### Logistic regression

```math
y_j \sim \text{binomial}(n_j, \text{logit}^{-1}(a + b x_j)),
```

with a uniform prior on ``(a, b)``.
"

# ╔═╡ 090441a1-51a1-4a60-a3f3-3b5e4842d774
stan_logistic = "
data {
  int J;
  vector[J] x;
  array[J] int n;
  array[J] int y;
}
parameters {
  real a;
  real b;
}
model {
  y ~ binomial_logit(n, a + b*x);
}
";

# ╔═╡ 6e1ad976-d70b-4fef-8c6d-560074c69f0c
begin
	fit_1 = stan(StanModel("golf_logistic", stan_logistic), Sample(); data = golf_data, seed = 1)
	post_1 = posterior_df(fit_1)
	gsummary(fit_1, ["a", "b"])
end

# ╔═╡ c131e6c1-1dad-4de0-9496-845afa0dee45
md" #### Figure 25.2: the fitted logistic regression (posterior mean) and 10 posterior draws of the curve. The book: ``a = 2.23``, ``b = -0.26``."

# ╔═╡ 6f36ebd4-284e-460b-a4c2-46f1558d286a
let f = Figure(; size = (650, 450))
	ax = golf_axis(f[1, 1]; title = "Fitted logistic regression")
	xg = range(0, 21; length = 200)
	for s in rand(Xoshiro(1), 1:nrow(post_1), 10)
		lines!(ax, xg, logistic.(post_1.a[s] .+ post_1.b[s] .* xg); color = (:grey, 0.5))
	end
	lines!(ax, xg, logistic.(mean(post_1.a) .+ mean(post_1.b) .* xg); color = :black)
	golf_points!(ax, golf_data)
	text!(ax, 10, 0.6; text = "Logistic regression,\na = $(round(mean(post_1.a); digits = 2)), b = $(round(mean(post_1.b); digits = 2))")
	f
end

# ╔═╡ c1063484-f80c-4681-abaf-12be4d0b2517
md"
### Modeling from first principles

The ball (radius ``r``) goes in if the angle of the shot is within ``\sin^{-1}((R - r)/x)`` of the center of the hole (radius ``R``). With a normal error of sd ``\sigma`` in the angle,

```math
\Pr(\text{success}) = 2 \Phi\left(\frac{\sin^{-1}((R - r)/x)}{\sigma}\right) - 1.
```
"

# ╔═╡ 2c60cd89-1fd3-4167-bcb8-ea310c9cd170
stan_angle_binomial = "
data {
  int J;
  vector[J] x;
  array[J] int n;
  array[J] int y;
  real r, R;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
}
parameters {
  real<lower=0> sigma;
}
model {
  vector[J] p;
  p = 2*Phi(threshold_angle / sigma) - 1;
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma * 180 / pi();
}
";

# ╔═╡ 05a58d2e-48e1-4880-b757-47519e599795
begin
	fit_2 = stan(StanModel("golf_angle_binomial", stan_angle_binomial), Sample(); data = golf_data, seed = 1)
	post_2 = posterior_df(fit_2)
	gsummary(fit_2, ["sigma", "sigma_degrees"])
end

# ╔═╡ fdeb8e64-2eac-42ba-91a8-f8b367f8c865
md" The book: ``\hat\sigma = 1.53`` degrees, standard error 0.02. #### Figure 25.4: the two models fit to the golf data."

# ╔═╡ e3061988-79fb-481c-8491-ed788eea822a
let f = Figure(; size = (650, 450))
	ax = golf_axis(f[1, 1]; title = "Two models fit to the golf putting data")
	xg = range(R - r + 0.001, 21; length = 300)
	lines!(ax, xg, logistic.(mean(post_1.a) .+ mean(post_1.b) .* xg); color = :black, label = "Logistic regression")
	lines!(ax, [0; R - r; xg], [1; 1; p_angle.(xg, mean(post_2.sigma))]; color = :red, label = "Geometry-based model")
	golf_points!(ax, golf_data)
	axislegend(ax; position = :rt)
	f
end

# ╔═╡ 97fd663b-bf8e-4b60-895b-a01034740d44
md"
The one-parameter geometry-based model fits much better than the two-parameter logistic regression.

### Testing the fitted model on new data

#### Figure 25.5: the new data (Broadie 2018, red), the old data (black) and the already-fit geometry-based model, extended to 75 feet.
"

# ╔═╡ 35d317e5-9d96-46f7-8c76-cb0ee5c5b2d8
let f = Figure(; size = (700, 450))
	ax = golf_axis(f[1, 1]; title = "Checking already-fit model to new data", xmax = 82)
	xg = range(R - r + 0.001, 82; length = 500)
	lines!(ax, [0; R - r; xg], [1; 1; p_angle.(xg, mean(post_2.sigma))]; color = :black)
	scatter!(ax, golf.x, golf.y ./ golf.n; color = :black, markersize = 7, label = "Old data")
	scatter!(ax, golf_new.x, golf_new.y ./ golf_new.n; color = :red, markersize = 7, label = "New data")
	axislegend(ax; position = :rt)
	f
end

# ╔═╡ 446c7c85-b28d-4e62-9cf1-18bfa863a3ab
md"
In the range 0-20 feet, the new success rates are much higher for short putts; beyond 20 feet they fall below the old model's predictions. Longer putts are harder than the angle alone explains.
"

# ╔═╡ Cell order:
# ╠═1ba20125-1f7f-4907-ab8b-640bce0159ff
# ╠═b69e118b-b9b0-421e-8fbb-9a31f9aa93d0
# ╠═57f72e2b-1a5d-4b4d-98ad-efcc70d65112
# ╟─9f4495bd-03e9-476d-be97-2adf263a6682
# ╟─53c8560d-3a83-4425-ae2a-2ea7b41d8b03
# ╠═45ce81d2-99f6-4c06-bf8a-611408a32577
# ╟─54d14a42-e5f0-4d48-bb08-13264bb253df
# ╠═c1f6dfb1-5969-4540-bf86-d10a44677136
# ╠═c8d4cdfc-6972-4e59-9160-e2531e97caba
# ╟─9b0614d1-6b34-4880-b8b6-3e5c4119bb79
# ╠═3e0b8715-c6cb-41ae-a345-122822a56633
# ╟─43857dcf-e3f7-48e2-806e-a29e37c085ac
# ╠═090441a1-51a1-4a60-a3f3-3b5e4842d774
# ╠═6e1ad976-d70b-4fef-8c6d-560074c69f0c
# ╟─c131e6c1-1dad-4de0-9496-845afa0dee45
# ╠═6f36ebd4-284e-460b-a4c2-46f1558d286a
# ╟─c1063484-f80c-4681-abaf-12be4d0b2517
# ╠═2c60cd89-1fd3-4167-bcb8-ea310c9cd170
# ╠═05a58d2e-48e1-4880-b757-47519e599795
# ╟─fdeb8e64-2eac-42ba-91a8-f8b367f8c865
# ╠═e3061988-79fb-481c-8491-ed788eea822a
# ╟─97fd663b-bf8e-4b60-895b-a01034740d44
# ╠═35d317e5-9d96-46f7-8c76-cb0ee5c5b2d8
# ╟─446c7c85-b28d-4e62-9cf1-18bfa863a3ab
