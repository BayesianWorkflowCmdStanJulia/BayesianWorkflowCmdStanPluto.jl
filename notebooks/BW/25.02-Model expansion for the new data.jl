### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 93c41129-9b11-4365-82a1-f97f48841bac
using Pkg

# ╔═╡ edb7af0b-eb71-4043-a68c-d549fd1770f5
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 0b18cc67-49f4-4c8f-a1dd-382a3e0150e8
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ e93ba9c0-2ac0-41ec-a42e-adf01d2eb3dc
md" ## Chapter 25.4-25.5 - Model building and expansion, golf putting: how hard the ball is hit, and a fudge factor."

# ╔═╡ f8a36cd6-be26-47bc-af10-601d5b2976c5
md" ##### Set page layout for notebook."

# ╔═╡ a007526c-48ed-4dfb-8ad6-6af331836453
notebook_layout()

# ╔═╡ 06022833-0076-4f88-86c4-40d27ae8dd76
md"""
Sections 25.4 and 25.5 of the book: the geometric model with a second parameter for the control over distance (Broadie 2018), fit to the new data with more than 600,000 putts; the problems caused by the huge counts at short distances, fixed with an error term; integrated PSIS-LOO; and a simpler model with a constant probability of botching the shot. Several models need Pathfinder initialization, as in the book.
"""

# ╔═╡ 6682f141-d35c-444d-9b5b-d41d4d5fb3f3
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

# ╔═╡ a7b3dc9c-a87c-412d-af0c-4653a4171bd0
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

# ╔═╡ 1aa11938-4cd3-4aaa-bef3-e6231a76fcf9
# Pathfinder draws as initial values (as cmdstanr's pathfinder() and init)
pathfinder_init(model; data = golf_new_data, num_paths = 20, init = nothing) =
	stan(model, Pathfinder(; num_paths, max_lbfgs_iters = 100); data, seed = 1, init);

# ╔═╡ 6ce3e76e-81f0-4208-9912-67fa5245f9b8
md"
### A model accounting for how hard the ball is hit

The putt also needs the distance ``u`` the ball would travel to be between ``x`` and ``x + 3`` feet (`distance_tolerance`), with ``u \sim \text{normal}(x + 1, (x + 1) \sigma_\text{distance})`` (`overshot` 1 foot):

```math
\Pr(\text{success}) = \left(2 \Phi\left(\frac{\sin^{-1}((R - r)/x)}{\sigma_\text{angle}}\right) - 1\right)
\left(\Phi\left(\frac{2}{(x + 1) \sigma_\text{distance}}\right) - \Phi\left(\frac{-1}{(x + 1) \sigma_\text{distance}}\right)\right),
```

with half-normal(0, 1) priors.
"

# ╔═╡ 835d1158-ffa3-4d80-a8f7-1dc7d11b3345
stan_angle_distance_binomial = "
data {
  int J;
  vector[J] x;
  array[J] int n;
  array[J] int y;
  real r, R;
  real overshot, distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance =
    Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
    Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance;
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
}
";

# ╔═╡ c5146fc8-c569-4d0e-bf12-704d8132b28e
begin
	m_3 = StanModel("golf_angle_distance_binomial", stan_angle_distance_binomial)
	fit_3_default = stan(m_3, Sample(); data = golf_new_data, seed = 1)
	fit_3 = stan(m_3, Sample(); data = golf_new_data, seed = 1, init = pathfinder_init(m_3))
	post_3 = posterior_df(fit_3)
	(default_inits = gsummary(fit_3_default, ["sigma_degrees", "sigma_distance"]),
	 pathfinder_inits = gsummary(fit_3, ["sigma_degrees", "sigma_distance"]))
end

# ╔═╡ c3f304e1-eac3-4908-9ef1-7f05b0cc167c
md"
With the default random inits the chains do not mix (high ``\widehat R``, tiny ESS: multimodality); Pathfinder initialization solves this.

#### Figure 25.7: (a) the fit, (b) the data at the shortest distances.
"

# ╔═╡ 73f14c27-fab7-433e-a40e-21951dfd7dd1
let f = Figure(; size = (700, 450))
	ax = golf_axis(f[1, 1]; title = "Checking model fit", xmax = 82)
	fit_curve!(ax, post_3)
	golf_points!(ax, golf_new_data)
	f
end

# ╔═╡ a8ccba9f-e6d9-403c-aed0-db54945aacd2
first(golf_new, 5)

# ╔═╡ 82cffdbb-c140-4c28-8233-2cb0007455d0
md"
The fit is poor in the middle of the curve: the huge counts at the shortest distances make the binomial likelihood fit those points almost exactly.

### Adding an error term

A normal approximation to the binomial with an added independent error: ``y_j / n_j \sim \text{normal}(p_j, \sqrt{p_j (1 - p_j)/n_j + \sigma_y^2})``.
"

# ╔═╡ e4ef1a2b-bb69-4e3f-a450-4cb96def4dbd
stan_angle_distance_normal_with_resids = "
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
  real distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) - 
               Phi((- overshot) ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance;
}
model {
  [sigma_angle, sigma_distance, sigma_y] ~ normal(0, 1);
  raw_proportion ~ normal(p, sqrt(p .* (1-p) ./ to_vector(n) + sigma_y^2));
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p;
}
";

# ╔═╡ ebf6785c-b2b4-453f-8a23-46889ab870ed
begin
	fit_4 = stan(StanModel("golf_angle_distance_normal_with_resids", stan_angle_distance_normal_with_resids), Sample(); data = golf_new_data, seed = 1)
	post_4 = posterior_df(fit_4)
	gsummary(fit_4, ["sigma_degrees", "sigma_distance", "sigma_y"])
end

# ╔═╡ 9edab476-5d67-49f4-97ea-38b9a75df7b9
md" The book: ``\sigma_\text{angle} = 1.02`` degrees, ``\sigma_\text{distance} = 0.08``, ``\sigma_y = 0.003``. #### Figure 25.8: fit and residuals of the model with the error term."

# ╔═╡ 2352192e-cb66-424e-a32b-7aa36c07e7fc
fit_and_residuals(post_4)

# ╔═╡ 3c092a65-e67e-49e4-9f7e-e6024879e332
md"
A good fit, with residuals below half a percentage point and no pattern.

### First try at fixing the hack: errors on the logit scale (failure)
"

# ╔═╡ 802b9462-0b28-4a53-b8d0-57cc5655482b
stan_angle_distance_binomial_with_logit_errors = "
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
  real distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_eta;
  vector[J] eta;
}
model {
  eta ~ normal(0, 1);
  [sigma_angle, sigma_distance, sigma_eta] ~ normal(0, 1);
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance =
    Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
    Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = inv_logit(logit(p_angle .* p_distance) + sigma_eta*eta);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
}
";

# ╔═╡ 7fc64b77-3978-4609-9c11-3ff49ae8db03
begin
	m_5 = StanModel("golf_angle_distance_binomial_with_logit_errors", stan_angle_distance_binomial_with_logit_errors)
	fit_5 = stan(m_5, Sample(); data = golf_new_data, seed = 1, init = pathfinder_init(m_5))
	post_5 = posterior_df(fit_5)
	gsummary(fit_5, ["sigma_degrees", "sigma_distance", "sigma_eta"])
end

# ╔═╡ e3a06520-ac08-4fb9-add5-ac800895a442
let f = Figure(; size = (700, 450))
	ax = golf_axis(f[1, 1]; title = "Checking model fit (logit errors)", xmax = 82)
	fit_curve!(ax, post_5)
	golf_points!(ax, golf_new_data)
	f
end

# ╔═╡ 8920a2d5-767b-4503-8487-14b0a1e79370
md"
With Pathfinder initialization the chains mix, but the fit is bad in the low range of ``x``: the shortest putts need probabilities extremely close to 1, which additive errors on the logit scale cannot give.

### Second try: multiplicative errors (success)

``p_j = p_\text{angle} \, p_\text{distance} \, (1 - \epsilon_j)`` with ``\epsilon_j \sim \text{exponential}(1/\sigma_\epsilon)`` in ``(0, 1)``. The Stan programs here are the book's with a `log_lik` added to the generated quantities, integrating ``\epsilon_j`` out with `integrate_1d` as the book's `golf_log_lik.stan` (which the book runs as standalone generated quantities).
"

# ╔═╡ 5213336f-cd90-4c97-87cd-39a0bfb97d2c
stan_prop_1 = "
functions {
  // exponential prior of epsilon times the binomial likelihood, to integrate epsilon out (golf_log_lik.stan)
  real integrand(real z, real notused, array[] real theta, array[] real X_j, array[] int data_j) {
    real sigma_epsilon = theta[1];
    real p_j = theta[2];
    real p = (z < 1) ? exp(exponential_lpdf(z | 1 / sigma_epsilon) + binomial_lpmf(data_j[2] | data_j[1], p_j * (1 - z))) : 0;
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
  real distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_epsilon;
  vector<lower=0, upper=1>[J] epsilon;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance =
    Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
    Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance .* (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  epsilon ~ exponential(1/sigma_epsilon);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p_angle .* p_distance;
  vector[J] log_lik;   // epsilon integrated out, as golf_log_lik.stan
  for (j in 1:J) {
    log_lik[j] = log(integrate_1d(integrand, 0, positive_infinity(), {sigma_epsilon, p_angle[j] * p_distance[j]},
                                  {0.0}, {n[j], y[j]}, 1e-6));
  }
}
";

# ╔═╡ 1d8d6d55-5e3b-4cb6-a67e-2e52901c1ac1
begin
	m_6 = StanModel("golf_prop_1", stan_prop_1)
	fit_6 = stan(m_6, Sample(); data = golf_new_data, seed = 1)
	post_6 = posterior_df(fit_6)
	gsummary(fit_6, ["sigma_degrees", "sigma_distance", "sigma_epsilon"])
end

# ╔═╡ b559a613-0efa-4f59-ba1d-df7120f4f5f0
md" #### Figure 25.9: fit and residuals of the binomial model with multiplicative errors."

# ╔═╡ b92182b8-eb0b-4548-b0fc-0c6315fab33f
fit_and_residuals(post_6)

# ╔═╡ f90b424e-46a9-44de-975e-058bfd6f8784
md"
The model overestimates the probabilities of short putts. Next, `distance_tolerance` becomes a parameter with a lognormal(log(3), 0.2) prior (initialized at the means of the previous model, as the book initializes from its fit):
"

# ╔═╡ 6f2787f2-cb67-42c0-9526-40ecf90a0397
stan_prop_2 = "
functions {
  // exponential prior of epsilon times the binomial likelihood, to integrate epsilon out (golf_log_lik.stan)
  real integrand(real z, real notused, array[] real theta, array[] real X_j, array[] int data_j) {
    real sigma_epsilon = theta[1];
    real p_j = theta[2];
    real p = (z < 1) ? exp(exponential_lpdf(z | 1 / sigma_epsilon) + binomial_lpmf(data_j[2] | data_j[1], p_j * (1 - z))) : 0;
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_epsilon;
  vector<lower=0, upper=1>[J] epsilon;
  real<lower=0> distance_tolerance;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
               Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance .* (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  distance_tolerance ~ lognormal(log(3), .2);
  epsilon ~ exponential(1/sigma_epsilon);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p_angle .* p_distance;
  vector[J] log_lik;   // epsilon integrated out, as golf_log_lik.stan
  for (j in 1:J) {
    log_lik[j] = log(integrate_1d(integrand, 0, positive_infinity(), {sigma_epsilon, p_angle[j] * p_distance[j]},
                                  {0.0}, {n[j], y[j]}, 1e-6));
  }
}
";

# ╔═╡ 5079c17a-5ec0-45b1-b14a-0c2206ed0035
begin
	m_7 = StanModel("golf_prop_2", stan_prop_2)
	init_7 = let p = post_6
		(sigma_angle = mean(p.sigma_angle), sigma_distance = mean(p.sigma_distance), sigma_epsilon = mean(p.sigma_epsilon),
		 epsilon = [mean(p[:, "epsilon.$j"]) for j in 1:golf_new_data.J], distance_tolerance = 3.0)
	end
	fit_7 = stan(m_7, Sample(); data = golf_new_data, seed = 1, init = init_7)
	post_7 = posterior_df(fit_7)
	gsummary(fit_7, ["sigma_degrees", "sigma_distance", "sigma_epsilon", "distance_tolerance"])
end

# ╔═╡ d3273ab4-d425-469e-a419-3d392cd279bb
md" #### Figure 25.10: fit and residuals with `distance_tolerance` estimated."

# ╔═╡ 557375db-f6b0-4c82-bc1e-93aa99b7eabe
fit_and_residuals(post_7)

# ╔═╡ 33d4fd23-f1db-4ea4-853f-b1c05b00caa0
(sd_residuals_model_6 = std([mean(post_6[:, "residual.$j"]) for j in 1:golf_new_data.J]),
 sd_residuals_model_7 = std([mean(post_7[:, "residual.$j"]) for j in 1:golf_new_data.J]))

# ╔═╡ f46bc314-40d5-44f0-b3c1-31f9e7bfe41a
md"
Smaller residuals (the book: the sd is halved). Finally `overshot` becomes a parameter too, lognormal(log(1), 0.2):
"

# ╔═╡ 5015c1d8-bf69-4bb6-ab80-bad5b05d9376
stan_prop_3 = "
functions {
  // exponential prior of epsilon times the binomial likelihood, to integrate epsilon out (golf_log_lik.stan)
  real integrand(real z, real notused, array[] real theta, array[] real X_j, array[] int data_j) {
    real sigma_epsilon = theta[1];
    real p_j = theta[2];
    real p = (z < 1) ? exp(exponential_lpdf(z | 1 / sigma_epsilon) + binomial_lpmf(data_j[2] | data_j[1], p_j * (1 - z))) : 0;
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_epsilon;
  vector<lower=0, upper=1>[J] epsilon;
  real<lower=0> distance_tolerance;
  real<lower=0> overshot;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
               Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance .* (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  distance_tolerance ~ lognormal(log(3), .2);
  overshot ~ lognormal(log(1), .2);
  epsilon ~ exponential(1/sigma_epsilon);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p_angle .* p_distance;
  vector[J] log_lik;   // epsilon integrated out, as golf_log_lik.stan
  for (j in 1:J) {
    log_lik[j] = log(integrate_1d(integrand, 0, positive_infinity(), {sigma_epsilon, p_angle[j] * p_distance[j]},
                                  {0.0}, {n[j], y[j]}, 1e-6));
  }
}
";

# ╔═╡ f2b7270f-5b49-443d-8df3-d1268fa1ac65
begin
	m_8 = StanModel("golf_prop_3", stan_prop_3)
	# Pathfinder started at the means of model 7, as the book initializes from fit_7
	init_8 = merge(init_7, (sigma_angle = mean(post_7.sigma_angle), sigma_distance = mean(post_7.sigma_distance),
		sigma_epsilon = mean(post_7.sigma_epsilon), epsilon = [mean(post_7[:, "epsilon.$j"]) for j in 1:golf_new_data.J],
		distance_tolerance = mean(post_7.distance_tolerance), overshot = 1.0))
	fit_8 = stan(m_8, Sample(); data = golf_new_data, seed = 1, init = pathfinder_init(m_8; num_paths = 40, init = init_8))
	post_8 = posterior_df(fit_8)
	gsummary(fit_8, ["sigma_degrees", "sigma_distance", "sigma_epsilon", "distance_tolerance", "overshot"])
end

# ╔═╡ b69d8a7d-4a90-43f9-ae6a-39c6a0fed8e9
let f = Figure(; size = (1000, 400))
	ax = golf_axis(f[1, 1]; title = "Checking model fit", xmax = 82)
	fit_curve!(ax, post_8)
	golf_points!(ax, golf_new_data)
	scatter(f[1, 2], post_8.distance_tolerance, post_8.overshot; markersize = 3, color = (:steelblue, 0.4),
		axis = (xlabel = "distance_tolerance", ylabel = "overshot"))
	f
end

# ╔═╡ 292753b4-c2c2-4fd3-92d7-b9be6e61021b
md"
`distance_tolerance` and `overshot` are strongly dependent in the posterior.

#### Integrated PSIS-LOO for the three models with multiplicative errors
"

# ╔═╡ 288afb37-20be-4f93-a681-445ab618e1fc
begin
	loo_golf(post) = psisloo(Matrix(post[:, [c for c in names(post) if startswith(c, "log_lik.")]]))
	l6, l7, l8 = loo_golf(post_6), loo_golf(post_7), loo_golf(post_8)
	p_loo(post, l) = sum(lme -> lme, [maximum(c) + log(mean(exp.(c .- maximum(c)))) for c in eachcol(Matrix(post[:, [c for c in names(post) if startswith(c, "log_lik.")]]))]) - l[1]
	(max_k = maximum.(getindex.((l6, l7, l8), 3)), p_loo = (p_loo(post_6, l6), p_loo(post_7, l7), p_loo(post_8, l8)),
	 comparison = loo_compare(["Distance tolerance and overshot parameters" => l8[2],
		"Distance tolerance parameter and overshot fixed" => l7[2], "Distance tolerance and overshot fixed" => l6[2]]))
end

# ╔═╡ 73180ec0-7eeb-4ff2-945d-3d1058de90cf
md"
The book: ``-0.6`` (0.3) and ``-13.0`` (4.5). Estimating `distance_tolerance` clearly helps; `overshot` adds little. With the ``\epsilon_j`` integrated out, ``p_\text{loo}`` is close to the number of remaining parameters (here about 3.2, 4.1 and 4.2 for 3, 4 and 5 parameters: `overshot` does not add an effective parameter).

### Simplifying the model: a constant error rate

``\epsilon`` constant over distances, the probability of botching the shot, with an exponential(10) prior. Three models again: `distance_tolerance` and `overshot` fixed, then estimated. The book initializes Pathfinder for the second and third models from the previous fits; here Pathfinder without inits works for both (Pathfinder started from the second model's fit ended in a worse mode for the third).
"

# ╔═╡ 18a28dc2-acf1-40ac-becf-c34b23f680ff
stan_const_1 = "
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
  real distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0, upper=1> epsilon;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance =
    Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
    Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance * (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  epsilon ~ exponential(10);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p;
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = binomial_lpmf(y[j] | n[j], p[j]);
}
";

# ╔═╡ 56cb6a9a-887d-408e-92fd-741df49c929b
stan_const_2 = "
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0, upper=1> epsilon;
  real<lower=0> distance_tolerance;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
               Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance * (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  distance_tolerance ~ lognormal(log(3), .2);
  epsilon ~ exponential(10);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p;
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = binomial_lpmf(y[j] | n[j], p[j]);
}
";

# ╔═╡ 6426b958-e367-41e4-a292-a8f6b5db299c
stan_const_3 = "
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0, upper=1> epsilon;  // epsilon is now a scalar, a single number for all distances!
  real<lower=0> distance_tolerance;
  real<lower=0> overshot;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
               Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance * (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  distance_tolerance ~ lognormal(log(3), .2);
  overshot ~ lognormal(log(1), .2);
  epsilon ~ exponential(10);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p;
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = binomial_lpmf(y[j] | n[j], p[j]);
}
";

# ╔═╡ 7e69c29e-33ed-4ede-b1e4-9bff24213f3c
begin
	m_9 = StanModel("golf_const_1", stan_const_1)
	m_10 = StanModel("golf_const_2", stan_const_2)
	m_11 = StanModel("golf_const_3", stan_const_3)
	fit_9 = stan(m_9, Sample(); data = golf_new_data, seed = 1)
	fit_10 = stan(m_10, Sample(); data = golf_new_data, seed = 1, init = pathfinder_init(m_10; num_paths = 40))
	fit_11 = stan(m_11, Sample(); data = golf_new_data, seed = 1, init = pathfinder_init(m_11; num_paths = 40))
	post_11 = posterior_df(fit_11)
	vars = ["sigma_degrees", "sigma_distance", "distance_tolerance", "overshot", "epsilon"]
	(model_9 = gsummary(fit_9, vars), model_10 = gsummary(fit_10, vars), model_11 = gsummary(fit_11, vars))
end

# ╔═╡ 413023fd-a753-4d07-a1c7-e08ac9c12e04
md"
The book's final fit: ``\sigma_\text{degrees} = 0.873``, ``\sigma_\text{distance} = 0.133``, `distance_tolerance` 4.35, `overshot` 1.05, ``\epsilon = 0.0006``: shots to about 0.9 degrees in angle and 13% in distance, aiming 1 foot past the hole, with a 6 in 10,000 chance of botching the shot.
"

# ╔═╡ 028fc4b9-7bd9-4e0c-8c48-40777cb3aa45
fit_and_residuals(post_11, "Checking model fit (constant error)")

# ╔═╡ 5dbf4a0d-e1ca-4719-80e9-449542683cff
begin
	l11 = loo_golf(post_11)
	(max_k_11 = maximum(l11[3]),
	 comparison = loo_compare(["Model 8 with varying error terms" => l8[2], "Model 11 with constant error term" => l11[2]]))
end

# ╔═╡ b66c8936-c27d-4c74-ae65-ee49ddacbefd
let f = Figure(; size = (650, 400))
	ax = Axis(f[1, 1]; xlabel = "Distance from hole (feet)", ylabel = "elpd_loo difference (model 8 - model 11)", xscale = log10)
	hlines!(ax, 0; color = :grey)
	scatter!(ax, golf_new.x, l8[2] .- l11[2]; color = :black)
	f
end

# ╔═╡ 80bb8218-b7e3-4538-a500-2b1b59da6cc9
md"
The constant-error model predicts worse according to LOO (here ``-30``, se 17; the book gives no numbers): the differences in the predicted probabilities are tiny, but they count heavily at the shortest distances with their huge numbers of putts (the last plot). There is also a high ``\hat k`` for the constant-error model, so its elpd estimate is not reliable for that distance. Still, the simpler model is preferred for its interpretable parameters and because it is easier to expand, for example to let the parameters vary by golfer.
"

# ╔═╡ Cell order:
# ╠═93c41129-9b11-4365-82a1-f97f48841bac
# ╠═edb7af0b-eb71-4043-a68c-d549fd1770f5
# ╠═0b18cc67-49f4-4c8f-a1dd-382a3e0150e8
# ╟─e93ba9c0-2ac0-41ec-a42e-adf01d2eb3dc
# ╟─f8a36cd6-be26-47bc-af10-601d5b2976c5
# ╠═a007526c-48ed-4dfb-8ad6-6af331836453
# ╟─06022833-0076-4f88-86c4-40d27ae8dd76
# ╠═6682f141-d35c-444d-9b5b-d41d4d5fb3f3
# ╠═a7b3dc9c-a87c-412d-af0c-4653a4171bd0
# ╠═1aa11938-4cd3-4aaa-bef3-e6231a76fcf9
# ╟─6ce3e76e-81f0-4208-9912-67fa5245f9b8
# ╠═835d1158-ffa3-4d80-a8f7-1dc7d11b3345
# ╠═c5146fc8-c569-4d0e-bf12-704d8132b28e
# ╟─c3f304e1-eac3-4908-9ef1-7f05b0cc167c
# ╠═73f14c27-fab7-433e-a40e-21951dfd7dd1
# ╠═a8ccba9f-e6d9-403c-aed0-db54945aacd2
# ╟─82cffdbb-c140-4c28-8233-2cb0007455d0
# ╠═e4ef1a2b-bb69-4e3f-a450-4cb96def4dbd
# ╠═ebf6785c-b2b4-453f-8a23-46889ab870ed
# ╟─9edab476-5d67-49f4-97ea-38b9a75df7b9
# ╠═2352192e-cb66-424e-a32b-7aa36c07e7fc
# ╟─3c092a65-e67e-49e4-9f7e-e6024879e332
# ╠═802b9462-0b28-4a53-b8d0-57cc5655482b
# ╠═7fc64b77-3978-4609-9c11-3ff49ae8db03
# ╠═e3a06520-ac08-4fb9-add5-ac800895a442
# ╟─8920a2d5-767b-4503-8487-14b0a1e79370
# ╠═5213336f-cd90-4c97-87cd-39a0bfb97d2c
# ╠═1d8d6d55-5e3b-4cb6-a67e-2e52901c1ac1
# ╟─b559a613-0efa-4f59-ba1d-df7120f4f5f0
# ╠═b92182b8-eb0b-4548-b0fc-0c6315fab33f
# ╟─f90b424e-46a9-44de-975e-058bfd6f8784
# ╠═6f2787f2-cb67-42c0-9526-40ecf90a0397
# ╠═5079c17a-5ec0-45b1-b14a-0c2206ed0035
# ╟─d3273ab4-d425-469e-a419-3d392cd279bb
# ╠═557375db-f6b0-4c82-bc1e-93aa99b7eabe
# ╠═33d4fd23-f1db-4ea4-853f-b1c05b00caa0
# ╟─f46bc314-40d5-44f0-b3c1-31f9e7bfe41a
# ╠═5015c1d8-bf69-4bb6-ab80-bad5b05d9376
# ╠═f2b7270f-5b49-443d-8df3-d1268fa1ac65
# ╠═b69d8a7d-4a90-43f9-ae6a-39c6a0fed8e9
# ╟─292753b4-c2c2-4fd3-92d7-b9be6e61021b
# ╠═288afb37-20be-4f93-a681-445ab618e1fc
# ╟─73180ec0-7eeb-4ff2-945d-3d1058de90cf
# ╠═18a28dc2-acf1-40ac-becf-c34b23f680ff
# ╠═56cb6a9a-887d-408e-92fd-741df49c929b
# ╠═6426b958-e367-41e4-a292-a8f6b5db299c
# ╠═7e69c29e-33ed-4ede-b1e4-9bff24213f3c
# ╟─413023fd-a753-4d07-a1c7-e08ac9c12e04
# ╠═028fc4b9-7bd9-4e0c-8c48-40777cb3aa45
# ╠═5dbf4a0d-e1ca-4719-80e9-449542683cff
# ╠═b66c8936-c27d-4c74-ae65-ee49ddacbefd
# ╟─80bb8218-b7e3-4538-a500-2b1b59da6cc9
