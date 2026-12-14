### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ c02461c5-87c8-4d6a-93e6-3c78e9fc2588
using Pkg

# ╔═╡ 7f28ba85-e2fa-47fb-b048-7ed2136a031a
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ f6d3682d-11f1-4f49-b2c6-622904d9cba6
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ b3ec7b98-9d7e-4feb-9aba-c8b25dba8505
md" ## Chapter 30.4 - Challenge of multimodality, differential equation for planetary motion: the full model."

# ╔═╡ 578dd56d-9f0d-4c12-8339-8d5bcd15583c
md" ##### Set page layout for notebook."

# ╔═╡ fce1ab43-c728-4d43-86ac-5330a29928af
notebook_layout()

# ╔═╡ 547444af-eabc-43c7-8988-44cce8f88126
md"""
The full model also estimates the initial position and momentum and the position of the star. The star's position has an effect similar to that of ``k``, which the conditional likelihood shows; Pathfinder initialization again gives well-mixing chains.
"""

# ╔═╡ 427a9703-b9e1-4c13-9e33-af6c0e42ccfb
md" ### 30.4 Analyzing the full model."

# ╔═╡ ad135cdf-f0ba-4952-92d3-1b33a1362627
md"
The simulated data of notebook 30.01.
"

# ╔═╡ ea9ebb02-b05e-4272-b2a8-d1fd35b00108
begin
	q_data = CSV.read(bw_datadir("planetary", "q_obs.csv"), DataFrame)
	q_obs = [q_data.qx q_data.qy]
	ts = q_data.t
	size(q_obs)
end

# ╔═╡ 1f4513f3-7a5e-4412-b3f5-8e65894c368d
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

# ╔═╡ 8b6bf906-2f8b-469e-affb-d12cce09b0f3
loglik(q_sim; sigma = 0.01) = sum(logpdf.(Normal.(q_sim[:, 1], sigma), q_obs[:, 1])) + sum(logpdf.(Normal.(q_sim[:, 2], sigma), q_obs[:, 2]));

# ╔═╡ 800e4344-3e03-4852-8d0a-5d8e3da4bb4e
begin
	star_x = -0.5:0.01:0.8
	lk_x = [loglik(solve_trajectory([1.0, 0.0], [0.0, 1.0], 0.001, 1.0, 1.0, ts; star = [x, 0.0])) for x in star_x]
	grid_x = -0.5:0.05:0.8; grid_y = -0.5:0.05:0.5
	lk_xy = [loglik(solve_trajectory([1.0, 0.0], [0.0, 1.0], 0.001, 1.0, 1.0, ts; star = [x, y])) for x in grid_x, y in grid_y]
	(maximum_at_x = star_x[argmax(lk_x)], maximum_at_xy = (grid_x[argmax(lk_xy)[1]], grid_y[argmax(lk_xy)[2]]))
end

# ╔═╡ ce18c7df-2fc9-4ce9-bd03-95d71c24c439
let
	f = Figure(; size = (1000, 400))
	ax1 = Axis(f[1, 1]; title = "a)", xlabel = "q*ˣ", ylabel = "Conditional log likelihood")
	lines!(ax1, star_x, lk_x; color = :black)
	ax2 = Axis(f[1, 2]; title = "b)", xlabel = "q*ˣ", ylabel = "q*ʸ")
	hm = heatmap!(ax2, grid_x, grid_y, lk_xy; colormap = :viridis)
	Colorbar(f[1, 3], hm; label = "log likelihood")
	f
end

# ╔═╡ 77ed2198-e3bd-4462-8b5b-d861c05267e4
md"
Figure 30.4: the conditional log likelihood when varying the star's position with the other parameters fixed: (a) only the ``x``-coordinate, (b) both coordinates. The local modes support the conjecture that moving the star acts like changing ``k``.
"

# ╔═╡ acece64f-794c-45ae-946f-0eab7f9b64d3
stan_planetary_motion_star = "
functions {
  vector ode(real t, vector y, real k, vector star, real m) {
    vector[2] q = y[1:2];
    vector[2] p = y[3:4];
    
    real r_cube = pow(dot_self(q - star), 1.5);
    
    vector[4] dydt;
    dydt[1:2] = p / m;
    dydt[3:4] = -k * (q - star) / r_cube;
    
    return dydt;
  }
}
data {
  int N;
  array[N, 2] real q_obs;
  array[N] real time;
  
  real<lower=0> sigma;
}
transformed data {
  real t0 = 0;
  int N_coord = 2;
  real m = 1.0;
  
  real<lower=0> sigma_x = sigma;
  real<lower=0> sigma_y = sigma;
  
  // ODE solver parameters
  real rel_tol = 1e-6;
  real abs_tol = 1e-6;
  int max_steps = 1000;
}
parameters {
  real<lower=0> k;
  vector[N_coord] q0;
  vector[N_coord] p0;
  vector[N_coord] star;
}
transformed parameters {
  vector[N_coord * 2] y0 = append_row(q0, p0);
  array[N] vector[N_coord * 2] y =
    ode_rk45_tol(ode, y0, t0, time, rel_tol, abs_tol, max_steps, k, star, m);
}
model {
  k ~ normal(1, 0.001); // prior derive based on solar system 
  // (still pretty uninformative)
  
  p0[1] ~ normal(0, 1);
  p0[2] ~ lognormal(0, 1); // impose p0 to be positive.
  q0 ~ normal(0, 1);
  star ~ normal(0, 0.5);
  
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

# ╔═╡ 5392e320-4001-44a7-9e46-ebd6ac463122
failed_paths(r) = count(l -> occursin(r"Pathfinder iteration: \d+ failed", l), eachline(r.log_files[1]));

# ╔═╡ bfe50dcc-4fa0-4c30-8183-c05e53393859
begin
	m_star = StanModel("planetary_motion_star", stan_planetary_motion_star)
	data_star = (N = 40, q_obs, time = collect(ts), sigma = 0.01)
	t_pth2 = @elapsed pth2 = stan(m_star, Pathfinder(; num_paths = 40, num_draws = 25, num_psis_draws = 1000, max_lbfgs_iters = 100);
		data = data_star, seed = 123, throw_on_error = false)
	# Pareto k of the importance ratios, from a run without resampling
	pth2_nr = stan(m_star, Pathfinder(; num_paths = 40, num_draws = 25, num_psis_draws = 1000, max_lbfgs_iters = 100, psis_resample = false);
		data = data_star, seed = 123, throw_on_error = false)
	pareto_k = let d = DataFrame(pth2_nr); importance_weights(d.lp__ .- d.lp_approx__)[2] end
	(seconds = round(t_pth2; digits = 1), failed_paths = failed_paths(pth2), pareto_k = round(pareto_k; digits = 2))
end

# ╔═╡ d1f70a09-2ea5-420e-86d6-88f75940c437
begin
	t_fit2p = @elapsed fit2p = stan(m_star, Sample(; num_warmup = 500, num_samples = 500);
		data = data_star, seed = 123, num_chains = 8, init = pth2)
	s2 = fit_summary(fit2p)
	(seconds = round(t_fit2p; digits = 1), divergent = sum(sampler_diagnostics(fit2p).divergent),
	 summary = s2[in.(s2.name, Ref(["lp__", "k", "q0[1]", "q0[2]", "p0[1]", "p0[2]", "star[1]", "star[2]"])), [:name, :Mean, :StdDev, :R_hat, :ESS_bulk, :ESS_tail]])
end

# ╔═╡ 8f3b0fd0-d9f5-4325-b20a-a9b34d4f5ad4
md"
Book: 40 Pathfinder paths take 3 seconds, 29 of 40 fail but fast, the Pareto ``\hat{k}`` diagnostic indicates a good approximation, and MCMC with 8 chains takes 25 seconds with good diagnostics.
"

# ╔═╡ 8d3f4cd0-d304-436d-91db-ade9a2988c3e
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

# ╔═╡ 7c4cbad0-9326-429e-af10-071e0c87f9cf
let
	post = DataFrame(fit2p)
	preds = reduce(vcat, [DataFrame(chain = c, t = 1:40,
		qx_pred_median = [median(post[post.chain .== c, "qx_pred.$t"]) for t in 1:40],
		qy_pred_median = [median(post[post.chain .== c, "qy_pred.$t"]) for t in 1:40]) for c in 1:8])
	stars = [[median(post[post.chain .== c, "star.1"]), median(post[post.chain .== c, "star.2"])] for c in 1:8]
	ppc_per_chain(preds, q_obs; stars)
end

# ╔═╡ e2de094c-da69-4654-a1ac-042035d99aba
md"
Figure 30.5b: the data and the posterior median predictions of each chain for the full model with Pathfinder initialization, with the median position of the star: all chains agree with the observations.
"

# ╔═╡ Cell order:
# ╠═c02461c5-87c8-4d6a-93e6-3c78e9fc2588
# ╠═7f28ba85-e2fa-47fb-b048-7ed2136a031a
# ╠═f6d3682d-11f1-4f49-b2c6-622904d9cba6
# ╟─b3ec7b98-9d7e-4feb-9aba-c8b25dba8505
# ╟─578dd56d-9f0d-4c12-8339-8d5bcd15583c
# ╠═fce1ab43-c728-4d43-86ac-5330a29928af
# ╟─547444af-eabc-43c7-8988-44cce8f88126
# ╟─427a9703-b9e1-4c13-9e33-af6c0e42ccfb
# ╟─ad135cdf-f0ba-4952-92d3-1b33a1362627
# ╠═ea9ebb02-b05e-4272-b2a8-d1fd35b00108
# ╠═1f4513f3-7a5e-4412-b3f5-8e65894c368d
# ╠═8b6bf906-2f8b-469e-affb-d12cce09b0f3
# ╠═800e4344-3e03-4852-8d0a-5d8e3da4bb4e
# ╠═ce18c7df-2fc9-4ce9-bd03-95d71c24c439
# ╟─77ed2198-e3bd-4462-8b5b-d861c05267e4
# ╠═acece64f-794c-45ae-946f-0eab7f9b64d3
# ╠═5392e320-4001-44a7-9e46-ebd6ac463122
# ╠═bfe50dcc-4fa0-4c30-8183-c05e53393859
# ╠═d1f70a09-2ea5-420e-86d6-88f75940c437
# ╟─8f3b0fd0-d9f5-4325-b20a-a9b34d4f5ad4
# ╠═8d3f4cd0-d304-436d-91db-ade9a2988c3e
# ╠═7c4cbad0-9326-429e-af10-071e0c87f9cf
# ╟─e2de094c-da69-4654-a1ac-042035d99aba
