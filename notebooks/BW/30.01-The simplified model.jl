### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 57433635-f4a8-4269-9acb-711b00776bc3
using Pkg

# ╔═╡ c92939dc-965d-467f-9a11-b0a32c81823f
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ c480fb8a-a2c4-49af-966e-372ee97587d2
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 3baefbce-ade1-44c4-8530-b01d603e7c31
md" ## Chapter 30.1-30.3 - Challenge of multimodality, differential equation for planetary motion: the simplified model."

# ╔═╡ 4a806d7c-1a4d-4233-bfe1-6de0b17a63f0
md" ##### Set page layout for notebook."

# ╔═╡ ac938afb-84c2-4748-b154-b05fb1089ba7
notebook_layout()

# ╔═╡ 8110f098-c069-4c9e-985f-831e8dd40643
md"""
A planet's motion around a star, described by Hamilton's equations, with noisy observations of its position. With simulated data, a simplified model that only estimates the gravitational factor ``k`` shows chains stuck in minor modes, which are slow as well. Pathfinder initialization solves both problems.
"""

# ╔═╡ 6f18bdf6-8dd4-4a01-a006-e8d528994e97
md" ### 30.1 Mechanistic model of motion."

# ╔═╡ d84bb516-5094-45c1-8d53-7617e71e69ed
md"
Simulated data: ``k = 1``, ``m = 1``, the star at ``(0, 0)``, ``q_0 = (1, 0)``, ``p_0 = (0, 1)``, 40 observations at ``t = 0.1, ..., 4`` with ``\sigma = 0.01``.
"

# ╔═╡ a64683f5-28c7-4b8e-a04f-a8f48f4478ed
stan_planetary_motion_sim = "
// It's assumed that the planet orbits a star at position (0, 0),
// and that the mass of the planet is negligable next to that of
// the star (meaning the star doesn't move).

functions {
  vector ode(real t, vector y, real m, real k) {
    vector[2] q = y[1:2];
    vector[2] p = y[3:4];
    real r_cube = pow(dot_self(q), 1.5);
    
    vector[4] dydt;
    dydt[1:2] = p / m;
    dydt[3:4] = -k * q / r_cube;
    
    return dydt;
  }
}
data {
  int N;
  real<lower=0> sigma_x;
  real<lower=0> sigma_y;
}
transformed data {
  // intial state at t = 0
  real t0 = 0;
  int n_coord = 2;
  vector[n_coord] q0 = to_vector({1.0, 0.0});
  vector[n_coord] p0 = to_vector({0.0, 1.0});
  vector[n_coord * 2] y0 = append_row(q0, p0);
  
  // model parameters
  real m = 1.0;
  real k = 1.0;
  
  // exact motion
  array[N] real t;
  for (n in 1 : N) {
    t[n] = (n * 1.0) / 10;
  }
  array[2] real x_r = {m, k};
  array[N] vector[n_coord * 2] y = ode_rk45(ode, y0, t0, t, m, k);
}
parameters {
  real phi;
}
model {
  phi ~ normal(0, 1);
}
generated quantities {
  array[N, 2] real q_obs;
  
  q_obs[ : , 1] = normal_rng(y[ : , 1], sigma_x);
  q_obs[ : , 2] = normal_rng(y[ : , 2], sigma_y);
}
";

# ╔═╡ 3ca3734a-6434-440b-82ea-0de69d5bcaef
begin
	sim = stan(StanModel("planetary_motion_sim", stan_planetary_motion_sim), Sample(; num_warmup = 1, num_samples = 2);
		data = (N = 40, sigma_x = 0.01, sigma_y = 0.01), seed = 123, num_chains = 1)
	q_obs = stan_variable(sim, "q_obs")[1, :, :]
	q_saved = CSV.read(bw_datadir("planetary", "q_obs.csv"), DataFrame)
	(max_difference_with_saved_data = maximum(abs.(q_obs .- [q_saved.qx q_saved.qy])),)
end

# ╔═╡ cf167150-06da-497b-88d1-48431354e4c1
let
	f = Figure(; size = (500, 450))
	ax = Axis(f[1, 1]; xlabel = "q_x", ylabel = "q_y", aspect = DataAspect())
	scatter!(ax, q_obs[:, 1], q_obs[:, 2]; color = :black, markersize = 6)
	text!(ax, q_obs[1, 1], q_obs[1, 2]; text = "t=1", align = (:left, :center), offset = (6, 0))
	text!(ax, q_obs[40, 1], q_obs[40, 2]; text = "t=40", align = (:left, :center), offset = (6, 0))
	f
end

# ╔═╡ 275bb08c-d415-4f2b-936c-de39de353447
md" ### 30.2 Analyzing a simplified model."

# ╔═╡ 894a1708-012b-462d-a4cb-b66823ecd6d8
md"
The simplified model estimates only ``k``, with a normal``^+(0, 1)`` prior.
"

# ╔═╡ 51f13fb4-11ae-47a7-ba89-1d8a7034c481
stan_planetary_motion = "
functions {
  vector ode(real t, vector y, real k, real m) {
    vector[2] q = y[1:2];
    vector[2] p = y[3:4];
    
    real r_cube = pow(dot_self(q), 1.5);
    
    vector[4] dydt;
    dydt[1:2] = p / m;
    dydt[3:4] = -k * q / r_cube;
    
    return dydt;
  }
}
data {
  int N;
  array[N, 2] real q_obs;
}
transformed data {
  real t0 = 0;
  int N_coord = 2;
  vector[N_coord] q0 = to_vector({1.0, 0.0});
  vector[N_coord] p0 = to_vector({0.0, 1.0});
  vector[N_coord * 2] y0 = append_row(q0, p0);
  
  real m = 1.0;
  
  array[N] real t;
  for (n in 1:N) {
    t[n] = n * 1.0 / 10;
  }
  
  real<lower=0> sigma_x = 0.01;
  real<lower=0> sigma_y = 0.01;
  
  // ODE solver parameters
  real rel_tol = 1e-6;
  real abs_tol = 1e-6;
  int max_steps = 1000;
}
parameters {
  real<lower=0> k;
}
transformed parameters {
  array[N] vector[N_coord * 2] y =
    ode_bdf_tol(ode, y0, t0, t, rel_tol, abs_tol, max_steps, k, m);
}
model {
  k ~ normal(0, 1);
  
  q_obs[ : , 1] ~ normal(y[ : , 1], sigma_x);
  q_obs[ : , 2] ~ normal(y[ : , 2], sigma_y);
}
generated quantities {
  array[N] real qx_pred;
  array[N] real qy_pred;
  
  qx_pred = normal_rng(y[ : , 1], sigma_x);
  qy_pred = normal_rng(y[ : , 2], sigma_y);
}
";

# ╔═╡ 45929433-3392-4ab2-b5ee-05c935010bdd
md"
8 chains with 500 warmup and 500 sampling iterations, from Stan's default initial values (``\log k^{(0)} \sim \text{uniform}(-2, 2)``). Some chains take about an hour, so, as in the book's code (which saves this fit), the saved draws, per-chain median predictions and run times are read from the support package. Set `rerun_default_init = true` to run it again.
"

# ╔═╡ 2cb8a678-44f1-4a27-a846-646d7cdc1eff
rerun_default_init = false;

# ╔═╡ 502152e0-1595-4bd1-b2ac-f78c04a228a2
begin
	m_planet = StanModel("planetary_motion", stan_planetary_motion)
	fit1 = if rerun_default_init
		let fit = stan(m_planet, Sample(; num_warmup = 500, num_samples = 500, save_warmup = true);
				data = (N = 40, q_obs), seed = 123, num_chains = 8)
			d = DataFrame(fit; warmup = true)
			post = d[d.draw .> 500, :]
			(draws = DataFrame(chain = d.chain, iteration = d.draw, warmup = d.draw .<= 500, lp__ = d.lp__, k = d.k),
			 preds = reduce(vcat, [DataFrame(chain = c, t = 1:40,
				qx_pred_median = [median(post[post.chain .== c, "qx_pred.$t"]) for t in 1:40],
				qy_pred_median = [median(post[post.chain .== c, "qy_pred.$t"]) for t in 1:40]) for c in 1:8]),
			 times = DataFrame(chain = 1:8, total_seconds = [c.timing["Total"] for c in CmdStan.stan_csvs(fit)]))
		end
	else
		(draws = CSV.read(bw_datadir("planetary", "fit1_default_init_draws.csv"), DataFrame),
		 preds = CSV.read(bw_datadir("planetary", "fit1_default_init_predictions.csv"), DataFrame),
		 times = CSV.read(bw_datadir("planetary", "fit1_default_init_times.csv"), DataFrame))
	end
	post1 = fit1.draws[.!fit1.draws.warmup, :]
	rhat_of(d, v) = let x = [d[d.chain .== c, v] for c in sort(unique(d.chain))], n = minimum(length, x)
		rhat(reduce(hcat, [xi[1:n] for xi in x]))
	end
	(rhat_lp = round(rhat_of(post1, :lp__); digits = 2), rhat_k = round(rhat_of(post1, :k); digits = 2))
end

# ╔═╡ f7628489-fb8c-4beb-9d3f-386a2e2c7f50
leftjoin(combine(groupby(post1, :chain), :k => (x -> round(mean(x); digits = 3)) => :k, :lp__ => (x -> round(mean(x))) => :lp__),
	select(fit1.times, :chain, :total_seconds => (x -> round.(x; digits = 1)) => :seconds); on = :chain)

# ╔═╡ c7257055-192c-480a-9def-851493a4e63c
md"
Book: run times from about 2 to 2000 seconds, and large ``\hat{R}`` values. The chains with the lowest log posterior density and the highest ``k`` are the slowest.
"

# ╔═╡ 1b4e3405-b7a3-492b-b485-5a76b71b96e3
let
	f = Figure(; size = (1000, 550))
	for (i, v) in enumerate([:lp__, :k])
		ax = Axis(f[i, 1]; ylabel = v == :lp__ ? "log-posterior" : "k", xlabel = i == 2 ? "Iteration" : "", yscale = v == :k ? log10 : identity)
		vspan!(ax, [0], [500]; color = (:grey, 0.2))
		for c in 1:8
			d = fit1.draws[fit1.draws.chain .== c, :]
			lines!(ax, d.iteration, d[:, v]; label = "chain $c")
		end
		i == 1 && Legend(f[1:2, 2], ax)
	end
	f
end

# ╔═╡ 64267149-4ae2-4172-82d7-7dc66576cfa2
md"
Figure 30.1: trace plots of the log posterior density and ``k``, including the warmup iterations (shaded). Each chain converges to a mode determined by its initial value; some modes are much less consistent with the data.
"

# ╔═╡ 98e35da1-7ba2-47cf-bd61-98f9d3163d63
# observed positions and the per-chain posterior median predictions (as ppc_plot2D in the book's tools.R)
function ppc_per_chain(preds, q_obs; stars = nothing)
	f = Figure(; size = (900, 850))
	for c in 1:8
		d = preds[preds.chain .== c, :]
		ax = Axis(f[cld(c, 3), mod1(c, 3)]; title = "chain $c", aspect = DataAspect())
		scatter!(ax, q_obs[:, 1], q_obs[:, 2]; marker = :cross, color = (:black, 0.5), markersize = 8)
		lines!(ax, d.qx_pred_median, d.qy_pred_median; color = :steelblue, linewidth = 2)
		stars === nothing || scatter!(ax, [stars[c][1]], [stars[c][2]]; marker = :star5, color = :orange, markersize = 14)
	end
	f
end;

# ╔═╡ 95e2ac27-0d3c-4dd0-9fca-37aff9e2a69c
ppc_per_chain(fit1.preds, q_obs)

# ╔═╡ 735c78f3-110e-45a6-8435-3fcb81880d92
md"
Figure 30.5a: the data (crosses) and the posterior median predictions of each chain: the chains in minor modes do not reproduce the observations.

The likelihood can be computed by quadrature for a grid of values of ``k``:
"

# ╔═╡ 3566a170-0d43-4857-a69e-e3637273c5db
# leapfrog integration of Hamilton's equations (as `solve_trajectory` in the book's tools.R),
# positions at the observation times ts
function solve_trajectory(q0, p0, dt, k, m, ts; star = [0.0, 0.0])
	dp_dt(q) = -k .* (q .- star) ./ sqrt(sum(abs2, q .- star))^3
	q_s = fill(NaN, length(ts), 2)
	q = copy(q0); p = copy(p0); t = 0.0; n = 1
	while t <= ts[end] + dt / 2
		if n <= length(ts) && abs(t - ts[n]) < dt / 10
			q_s[n, :] .= q
			n += 1
		end
		p = p .+ 0.5 * dt .* dp_dt(q)
		q = q .+ p ./ m .* dt
		p = p .+ 0.5 * dt .* dp_dt(q)
		t += dt
	end
	q_s
end;

# ╔═╡ e3f396ae-5e37-443b-95fa-eaad10a848e9
loglik(q_sim; sigma = 0.01) = sum(logpdf.(Normal.(q_sim[:, 1], sigma), q_obs[:, 1])) + sum(logpdf.(Normal.(q_sim[:, 2], sigma), q_obs[:, 2]));

# ╔═╡ 72b790d2-c738-4e99-ac97-60b57cbdb3b3
begin
	ts = (1:40) ./ 10
	ks = 0.2:0.01:9.0
	t_quad = @elapsed lk = [loglik(solve_trajectory([1.0, 0.0], [0.0, 1.0], 0.001, k, 1.0, ts)) + logpdf(Normal(0, 1), k) for k in ks]
	(seconds = round(t_quad; digits = 1), k_at_maximum = ks[argmax(lk)])
end

# ╔═╡ b50a8a30-92bb-4089-89df-824381225e29
let
	f = Figure(; size = (800, 350))
	ax = Axis(f[1, 1]; xlabel = "k", ylabel = "log joint")
	lines!(ax, ks, lk; color = :black)
	f
end

# ╔═╡ bc8e6b5b-1ec3-4dbf-ad49-c16ec808855c
md"
Figure 30.2: the log joint density for ``k``: a dominating mode near ``k = 1`` and local modes as ``k`` increases, due to the periodic trajectory.
"

# ╔═╡ 5268a33d-0498-4460-8597-00827659d3c3
let
	f = Figure(; size = (600, 550))
	ax = Axis(f[1, 1]; xlabel = "q_x", ylabel = "q_y", aspect = DataAspect())
	sims = Dict(k => solve_trajectory([1.0, 0.0], [0.0, 1.0], 0.001, k, 1.0, ts) for k in [0.5, 1.6, 2.16, 3.0])
	scatter!(ax, q_obs[:, 1], q_obs[:, 2]; color = :black, markersize = 6, label = "k = 1.0 (data)")
	for (k, c) in zip([0.5, 1.6, 2.16, 3.0], [:red, :green, :blue, :purple])
		lines!(ax, sims[k][:, 1], sims[k][:, 2]; color = (c, 0.6), label = "k = $k")
		scatter!(ax, sims[k][:, 1], sims[k][:, 2]; color = c, marker = :cross, markersize = 7)
	end
	n = 35
	scatter!(ax, [q_obs[n, 1]], [q_obs[n, 2]]; color = :black, markersize = 14)
	for k in [1.6, 2.16]
		lines!(ax, [q_obs[n, 1], sims[k][n, 1]], [q_obs[n, 2], sims[k][n, 2]]; color = :black, linestyle = :dash)
	end
	xlims!(ax, -1.6, 1.6); ylims!(ax, -1.6, 1.6)
	axislegend(ax; position = :lb, labelsize = 10)
	f
end

# ╔═╡ 6e092c10-c832-4bd5-9d21-ed428a5bfba2
let n = 35, s(k) = solve_trajectory([1.0, 0.0], [0.0, 1.0], 0.001, k, 1.0, ts)
	(distance_obs35_k_2_16 = round(sqrt(sum(abs2, q_obs[n, :] .- s(2.16)[n, :])); digits = 3),
	 distance_obs35_k_1_6 = round(sqrt(sum(abs2, q_obs[n, :] .- s(1.6)[n, :])); digits = 3))
end

# ╔═╡ 7db8674e-02b6-4990-a10f-0f027b9e583c
md"
Figure 30.3: orbits simulated for several values of ``k``. As ``k`` changes, some simulated points get closer to their observed counterparts by chance: the 35th observation (large dot) is closer to the position simulated with ``k = 2.16`` than to the one with ``k = 1.6``. This creates the wiggles in the tail of the likelihood.
"

# ╔═╡ 33934662-8600-4fe2-b984-b7489105d351
md" ### 30.3 Improving the inference."

# ╔═╡ 14598463-8475-4cef-aee8-12f36e15122e
md"
Pathfinder with 40 paths from the default initial values, then MCMC initialized with Pathfinder draws:
"

# ╔═╡ 254e4a70-752c-4eb9-b15e-2fbaa536cef9
failed_paths(r) = count(l -> occursin(r"Pathfinder iteration: \d+ failed", l), eachline(r.log_files[1]));

# ╔═╡ ed7decc9-a407-4fcd-bf21-b2bf8f09d2da
begin
	t_pth1 = @elapsed pth1 = stan(m_planet, Pathfinder(; num_paths = 40, num_draws = 25, num_psis_draws = 1000, max_lbfgs_iters = 100);
		data = (N = 40, q_obs), seed = 123, throw_on_error = false)
	(seconds = round(t_pth1; digits = 1), failed_paths = failed_paths(pth1), k = round.(quantile(DataFrame(pth1).k, [0.05, 0.5, 0.95]); digits = 4))
end

# ╔═╡ 3882322b-b1cc-4814-b0bf-c109bbc94b52
begin
	t_fit1p = @elapsed fit1p = stan(m_planet, Sample(; num_warmup = 500, num_samples = 500);
		data = (N = 40, q_obs), seed = 123, num_chains = 8, init = pth1)
	s = fit_summary(fit1p)
	(seconds = round(t_fit1p; digits = 1), summary = s[in.(s.name, Ref(["lp__", "k"])), [:name, :Mean, :StdDev, :R_hat, :ESS_bulk, :ESS_tail]])
end

# ╔═╡ 759b8f08-fb85-45e7-8618-2c8d8a0d8287
md"
Book: 40 Pathfinder paths take 15 seconds and 10 of 40 fail (fast); MCMC for all 8 chains then takes 1 second, and the convergence diagnostics look good.
"

# ╔═╡ Cell order:
# ╠═57433635-f4a8-4269-9acb-711b00776bc3
# ╠═c92939dc-965d-467f-9a11-b0a32c81823f
# ╠═c480fb8a-a2c4-49af-966e-372ee97587d2
# ╟─3baefbce-ade1-44c4-8530-b01d603e7c31
# ╟─4a806d7c-1a4d-4233-bfe1-6de0b17a63f0
# ╠═ac938afb-84c2-4748-b154-b05fb1089ba7
# ╟─8110f098-c069-4c9e-985f-831e8dd40643
# ╟─6f18bdf6-8dd4-4a01-a006-e8d528994e97
# ╟─d84bb516-5094-45c1-8d53-7617e71e69ed
# ╠═a64683f5-28c7-4b8e-a04f-a8f48f4478ed
# ╠═3ca3734a-6434-440b-82ea-0de69d5bcaef
# ╠═cf167150-06da-497b-88d1-48431354e4c1
# ╟─275bb08c-d415-4f2b-936c-de39de353447
# ╟─894a1708-012b-462d-a4cb-b66823ecd6d8
# ╠═51f13fb4-11ae-47a7-ba89-1d8a7034c481
# ╟─45929433-3392-4ab2-b5ee-05c935010bdd
# ╠═2cb8a678-44f1-4a27-a846-646d7cdc1eff
# ╠═502152e0-1595-4bd1-b2ac-f78c04a228a2
# ╠═f7628489-fb8c-4beb-9d3f-386a2e2c7f50
# ╟─c7257055-192c-480a-9def-851493a4e63c
# ╠═1b4e3405-b7a3-492b-b485-5a76b71b96e3
# ╟─64267149-4ae2-4172-82d7-7dc66576cfa2
# ╠═98e35da1-7ba2-47cf-bd61-98f9d3163d63
# ╠═95e2ac27-0d3c-4dd0-9fca-37aff9e2a69c
# ╟─735c78f3-110e-45a6-8435-3fcb81880d92
# ╠═3566a170-0d43-4857-a69e-e3637273c5db
# ╠═e3f396ae-5e37-443b-95fa-eaad10a848e9
# ╠═72b790d2-c738-4e99-ac97-60b57cbdb3b3
# ╠═b50a8a30-92bb-4089-89df-824381225e29
# ╟─bc8e6b5b-1ec3-4dbf-ad49-c16ec808855c
# ╠═5268a33d-0498-4460-8597-00827659d3c3
# ╠═6e092c10-c832-4bd5-9d21-ed428a5bfba2
# ╟─7db8674e-02b6-4990-a10f-0f027b9e583c
# ╟─33934662-8600-4fe2-b984-b7489105d351
# ╟─14598463-8475-4cef-aee8-12f36e15122e
# ╠═254e4a70-752c-4eb9-b15e-2fbaa536cef9
# ╠═ed7decc9-a407-4fcd-bf21-b2bf8f09d2da
# ╠═3882322b-b1cc-4814-b0bf-c109bbc94b52
# ╟─759b8f08-fb85-45e7-8618-2c8d8a0d8287
