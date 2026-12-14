### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ a1e44536-1ec4-46de-990c-af77ae47be04
using Pkg

# ╔═╡ b76c575c-aca7-49ae-89bf-9db51a58cd64
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ e5ab24c0-3cf9-4f63-a145-6fc3370523de
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ b3469898-dff6-474b-b636-a3d3338da530
md" ## Chapter 26.3-26.4 - Model building with latent variables: state decoding and model checking."

# ╔═╡ 87deaa51-baa4-43f7-87b9-eff5271813c5
md" ##### Set page layout for notebook."

# ╔═╡ 88a91571-a952-4483-9208-4a6f31612ae1
notebook_layout()

# ╔═╡ 0385d09a-0016-4a3e-bb2f-0ffe485dcaaf
md"""
The two-state HMM of notebook 26.01 is refitted and relabeled. The generated quantities give local state probabilities (forward-backward algorithm), state sequences (forward-filtering backward-sampling) and forecast pseudo-residuals. The extensions of Section 26.4 are in notebooks 26.03 and 26.04.
"""

# ╔═╡ 44bf7510-899c-4957-934a-bf02bfd1e000
begin
	# positions every 5 minutes; tracks are split at gaps of more than 30 minutes
	sharks = CSV.read(bw_datadir("sharks", "whiteshark_tracks.csv"), DataFrame;
		stripwhitespace = false, types = Dict(:dateTime => String))
	# great-circle distance (km) and initial bearing between two positions, as `moveHMM::prepData(type = "LL")`
	function gcdist(lon1, lat1, lon2, lat2)
		φ1, φ2, Δφ, Δλ = deg2rad(lat1), deg2rad(lat2), deg2rad(lat2 - lat1), deg2rad(lon2 - lon1)
		2 * 6371.0 * asin(sqrt(sin(Δφ / 2)^2 + cos(φ1) * cos(φ2) * sin(Δλ / 2)^2))
	end
	function bearing(lon1, lat1, lon2, lat2)
		φ1, φ2, Δλ = deg2rad(lat1), deg2rad(lat2), deg2rad(lon2 - lon1)
		atan(sin(Δλ) * cos(φ2), cos(φ1) * sin(φ2) - sin(φ1) * cos(φ2) * cos(Δλ))
	end
	wrap_angle(a) = mod(a + π, 2π) - π
	# step t goes from position t to t + 1, the turning angle at t uses positions t - 1, t and t + 1
	let d = sharks, n = nrow(d)
		same(t, u) = d.SharksexTrackNo[t] == d.SharksexTrackNo[u] && !ismissing(d.Lat[t]) && !ismissing(d.Lat[u])
		d.step = Vector{Union{Missing, Float64}}(missing, n)
		d.angle = Vector{Union{Missing, Float64}}(missing, n)
		for t in 1:(n - 1)
			same(t, t + 1) || continue
			d.step[t] = gcdist(d.Long[t], d.Lat[t], d.Long[t + 1], d.Lat[t + 1])
			if t > 1 && same(t - 1, t) && d.step[t] > 0 && gcdist(d.Long[t - 1], d.Lat[t - 1], d.Long[t], d.Lat[t]) > 0
				d.angle[t] = wrap_angle(bearing(d.Long[t], d.Lat[t], d.Long[t + 1], d.Lat[t + 1]) -
					bearing(d.Long[t - 1], d.Lat[t - 1], d.Long[t], d.Lat[t]))
			end
		end
	end
	# as in the book: drop two short tracks, code missing values and 4 steps over 1.5 km as -100
	ws = filter(r -> !(r.SharksexTrackNo in ("WSF9 T4", "WSF9 T3 B ")), sharks)
	steplength = [ismissing(x) || x > 1.5 ? -100.0 : x for x in ws.step]
	turnangle = [ismissing(x) ? -100.0 : x for x in ws.angle]
	track_names = sort(unique(ws.SharksexTrackNo))
	track_index = [findfirst(==(s), track_names) for s in ws.SharksexTrackNo]
	minute_of_day = [parse(Int, x[12:13]) * 60 + parse(Int, x[15:16]) for x in ws.dateTime]
	hmm_data = (Nstates = 2, Tlen = nrow(ws), track_index, steplength, angle = turnangle, Ntracks = length(track_names))
	(observations = nrow(ws), tracks = length(track_names), sharks = length(unique(ws.SharkName)),
		steps = count(>=(0), steplength), zero_steps = count(==(0), steplength), angles = count(>(-π), turnangle))
end

# ╔═╡ acf685da-d9e6-4d54-8cc1-a902897a72a3
stan_hmm = "
//
// This Stan program fits an N-state hidden Markov model
// with state-dependent distributions for step length (>=0)
// and turning angle (-pi, pi)
// 
// Parameters to be estimated: 
//   location(mu)/scale(sigma)/zero point mass(mixp) for 
//     step length distributions
//   xangle/yangle for turning angle distributions
//   entries of transition probability matrix (gamma)
//   entries of initial state distribution (initial_dist)
//

data {
  int<lower=0> Nstates;
  int<lower=0> Tlen;
  array[Tlen] int track_index;
  
  vector[Tlen] steplength;
  vector[Tlen] angle;
  
  int<lower=0> Ntracks;
}

parameters {
  //positive_ordered[Nstates] mu;
  vector<lower=0>[Nstates] mu;
  vector<lower=0>[Nstates] sigma;
  vector<lower=0, upper=1>[Nstates] mixp;
  
  vector[Nstates] xangle;
  vector[Nstates] yangle;
  
  array[Nstates] simplex[Nstates] tpm;
  simplex[Nstates] initial_dist;
}

transformed parameters{
  vector[Nstates] shape = mu .* mu ./(sigma .* sigma);
  vector[Nstates] rate = mu ./ (sigma .* sigma);
  matrix[Nstates, Nstates] tpm_matrix;
  vector[Nstates] loc;
  vector[Nstates] kappa;
  for(n in 1:Nstates){
    loc[n] = atan2(yangle[n], xangle[n]);
    kappa[n] = sqrt(xangle[n]*xangle[n] + yangle[n]*yangle[n]); 
  }
  for(i in 1:Nstates)
    for(j in 1:Nstates)
      tpm_matrix[i,j] = tpm[i,j];
}

model {
  vector[Nstates] lalpha;
  vector[Nstates] lalpha_temp;
  array[Nstates] vector[Nstates] log_tpm_tr;
  
  // prior distributions
  mu ~ normal(0.15, 0.05);
  sigma ~ student_t(3, 0, 1);
  xangle ~ normal(0, 1);
  yangle ~ normal(0, 0.5);
  mixp ~ beta(10, 1);

  // log/transpose tpm
  for(i in 1:Nstates)
    for(j in 1:Nstates) 
      log_tpm_tr[j,i] = log(tpm[i,j]);

  // likelilhood computation
  for(n in 1:Nstates){
    lalpha[n] = log(initial_dist[n]);
    if(steplength[1] > 0)
      lalpha[n] = lalpha[n] + log(mixp[n]) +
        gamma_lpdf(steplength[1]| shape[n], rate[n]);
    if(steplength[1]==0)
      lalpha[n] = lalpha[n] + log(1-mixp[n]); 
    if(angle[1] > (-pi())) 
      lalpha[n] = lalpha[n] + von_mises_lpdf(angle[1] | loc[n], kappa[n]);
  }
  
  for(t in 2:Tlen){
    if(track_index[t]!=track_index[t-1]){
      for(n in 1:Nstates){
        lalpha_temp[n] = log(initial_dist[n]);
        if(steplength[t]>0)
          lalpha_temp[n] = lalpha_temp[n] + log(mixp[n]) +
            gamma_lpdf(steplength[t]| shape[n], rate[n]); 
        if(steplength[t]==0)
          lalpha_temp[n] = lalpha_temp[n] + log(1-mixp[n]); 
        if(angle[t] > (-pi()))  
          lalpha_temp[n] = lalpha_temp[n] + 
            von_mises_lpdf(angle[t]| loc[n], kappa[n]);
      }
    } else {
      for(n in 1:Nstates){
        lalpha_temp[n] = log_sum_exp(to_vector(log_tpm_tr[n]) + lalpha); 
        if(steplength[t]>0)
          lalpha_temp[n] = lalpha_temp[n] + log(mixp[n]) +
            gamma_lpdf(steplength[t]| shape[n], rate[n]); 
        if(steplength[t]==0)
          lalpha_temp[n] = lalpha_temp[n] + log(1-mixp[n]); 
        if(angle[t] > (-pi()))  
          lalpha_temp[n] = lalpha_temp[n] + 
            von_mises_lpdf(angle[t]| loc[n], kappa[n]);
      }
    }  
    lalpha = lalpha_temp;
    if(t == Tlen || track_index[t+1]!=track_index[t])
      target+=log_sum_exp(lalpha);
  }
}


generated quantities {
  // only these are saved; the forward and backward variables stay local
  vector[Tlen] state1_prob;
  array[Tlen] int state_sequence;
  vector[Tlen] pseudo_residuals;
  array[Ntracks] real llike;
  {
    array[Tlen] vector[Nstates] state_probs;
  
    array[Tlen] vector[Nstates] lalpha_mat;
    array[Tlen] vector[Nstates] lbeta_mat;
    array[Nstates] vector[Nstates] log_tpm_tr;
    array[Nstates] vector[Nstates] log_tpm;
    vector[Nstates] ps_temp;
    
    vector[Nstates] lbeta_temp;
    vector[Nstates] ffbs_prob_unnorm;
    vector[Nstates] ffbs_prob_norm;
    
    // log/transpose tpm
    for(i in 1:Nstates){
      for(j in 1:Nstates){ 
        log_tpm_tr[j,i] = log(tpm[i,j]);
        log_tpm[i,j] = log(tpm[i,j]);
      }
    }
    
    // forward-backward algorithm for local state decoding
    for(n in 1:Nstates){
      lalpha_mat[1,n] = log(initial_dist[n]);
      if(steplength[1] > 0)
        lalpha_mat[1,n] = lalpha_mat[1,n] + log(mixp[n]) +
          gamma_lpdf(steplength[1]| shape[n], rate[n]);
      if(steplength[1]==0)
        lalpha_mat[1,n] = lalpha_mat[1,n] + log(1-mixp[n]); 
      if(angle[1] > (-pi())) 
        lalpha_mat[1,n] = lalpha_mat[1,n] + von_mises_lpdf(angle[1] | loc[n], kappa[n]);
    }
    
    for(t in 2:Tlen){
      if(track_index[t]!=track_index[t-1]){
        for(n in 1:Nstates){
          lalpha_mat[t,n] = log(initial_dist[n]);
          if(steplength[t]>0)
            lalpha_mat[t,n] = lalpha_mat[t,n] + log(mixp[n]) +
              gamma_lpdf(steplength[t]| shape[n], rate[n]); 
          if(steplength[t]==0)
            lalpha_mat[t,n] = lalpha_mat[t,n] + log(1-mixp[n]); 
          if(angle[t] > (-pi()))  
            lalpha_mat[t,n] = lalpha_mat[t,n] + 
              von_mises_lpdf(angle[t]| loc[n], kappa[n]);
        }
      } else {      
        for(n in 1:Nstates){
          lalpha_mat[t,n] = log_sum_exp(to_vector(log_tpm_tr[n]) + lalpha_mat[t-1]); 
          if(steplength[t]>0)
            lalpha_mat[t,n] = lalpha_mat[t,n] + log(mixp[n]) +
              gamma_lpdf(steplength[t]| shape[n], rate[n]); 
          if(steplength[t]==0)
            lalpha_mat[t,n] = lalpha_mat[t,n] + log(1-mixp[n]); 
          if(angle[t] > (-pi()))  
            lalpha_mat[t,n] = lalpha_mat[t,n] + 
              von_mises_lpdf(angle[t]| loc[n], kappa[n]);
        }
      }
      if(t == Tlen || track_index[t+1]!=track_index[t])
        llike[track_index[t]]=log_sum_exp(lalpha_mat[t]);
    }
  
    lbeta_mat[Tlen] = rep_vector(0, Nstates);
  
    for(tt in 1:(Tlen-1)) {
      if(track_index[Tlen - tt+1]!=track_index[Tlen - tt]){
        lbeta_mat[Tlen-tt] = rep_vector(0, Nstates);
      } else{
        for(n in 1:Nstates){
          for(m in 1:Nstates){
            lbeta_temp[m] = log_tpm[n,m]; 
            if(steplength[Tlen-tt+1]>0)
              lbeta_temp[m] = lbeta_temp[m] + log(mixp[m]) +
                gamma_lpdf(steplength[Tlen-tt+1]| shape[m], rate[m]); 
            if(steplength[Tlen-tt+1]==0)
              lbeta_temp[m] = lbeta_temp[m] + log(1-mixp[m]); 
            if(angle[Tlen-tt+1] > (-pi()))  
              lbeta_temp[m] = lbeta_temp[m] + 
                von_mises_lpdf(angle[Tlen-tt+1]| loc[m], kappa[m]);
          }
          lbeta_mat[Tlen-tt,n] = log_sum_exp(lbeta_temp + lbeta_mat[Tlen-tt+1]); 
        }
      }
    }
    
    for(t in 1:Tlen){
      for(n in 1:Nstates){
        state_probs[t,n] = exp(lalpha_mat[t,n] + lbeta_mat[t,n] - llike[track_index[t]]);
      }
    }
    
    // forward-filtering backward-sampling for state sequence samples
    int t_star; 
    state_sequence[Tlen] = categorical_rng(state_probs[Tlen]);
    for(t in 1:(Tlen-1)) {
      t_star = Tlen - t;
      if(track_index[t_star]!=track_index[t_star +1]) {
        state_sequence[t_star] = categorical_rng(state_probs[t_star]);
      } else {
        ffbs_prob_unnorm = exp(log_tpm_tr[state_sequence[t_star+1]] + 
          lalpha_mat[t_star]);
        ffbs_prob_norm = ffbs_prob_unnorm/sum(ffbs_prob_unnorm);
        state_sequence[t_star] = categorical_rng(ffbs_prob_norm);
      }
    }
    
    // forecast pseudo-residuals
    for(tt in 1:Tlen) {
      if(tt == 1 || track_index[tt] != track_index[tt-1] || steplength[tt] < 0){
        pseudo_residuals[tt] =  0;      
      } else {
        for(n in 1:Nstates){
            ps_temp[n] = log_sum_exp(to_vector(log_tpm_tr[n]) + lalpha_mat[tt-1]);
          if(steplength[tt]>0)
            ps_temp[n] = ps_temp[n] + bernoulli_lcdf(1 | mixp[n]) + 
              gamma_lcdf(steplength[tt]| shape[n], rate[n]); 
          if(steplength[tt]==0)
            ps_temp[n] = ps_temp[n] + bernoulli_lcdf(0 | mixp[n]);  
          if(angle[tt] > (-pi()))  
            ps_temp[n] = ps_temp[n] + 
                von_mises_lcdf(angle[tt]| loc[n], kappa[n]);
   
        }
          pseudo_residuals[tt] = inv_Phi(exp(log_sum_exp(ps_temp) - 
                                         log_sum_exp(lalpha_mat[tt-1])));
      }
    }
    
  
    state1_prob = to_vector(state_probs[:, 1]);
  }
}
";

# ╔═╡ 4c304503-66a5-4d15-bbb1-778cb30453a4
mu_inits(n; seed = 1) = (rng = Xoshiro(seed); [(mu = sort(rand(rng, 2) .* 0.5),) for _ in 1:n])

# ╔═╡ 86c2ff09-37ce-4bb1-8dc5-845b18e33d23
begin
	m_hmm = StanModel("shark_hmm", stan_hmm)
	# the generated quantities are long (4 vectors of length 4584); keep every 4th draw
	fit_hmm = stan(m_hmm, Sample(; num_samples = 1000, thin = 4); data = hmm_data, seed = 1, init = mu_inits(4))
	draws_hmm = DataFrame(fit_hmm)
	size(draws_hmm)
end

# ╔═╡ c712b87f-15e0-43eb-817f-7de35cdb2438
begin
	# label switching: relabel each draw so that state 1 has the smaller step-length mean
	function relabel(d)
		swap = d[:, "mu.1"] .> d[:, "mu.2"]
		r = copy(d)
		pick(a, b) = ifelse.(swap, d[:, b], d[:, a])
		for p in ("mu", "sigma", "mixp", "xangle", "yangle", "shape", "rate", "loc", "kappa", "initial_dist")
			r[:, "$p.1"], r[:, "$p.2"] = pick("$p.1", "$p.2"), pick("$p.2", "$p.1")
		end
		r[:, "tpm.1.1"], r[:, "tpm.2.2"] = pick("tpm.1.1", "tpm.2.2"), pick("tpm.2.2", "tpm.1.1")
		r[:, "tpm.1.2"], r[:, "tpm.2.1"] = pick("tpm.1.2", "tpm.2.1"), pick("tpm.2.1", "tpm.1.2")
		for c in names(d)
			startswith(c, "state1_prob.") && (r[!, c] = ifelse.(swap, 1 .- d[:, c], d[:, c]))
			startswith(c, "state_sequence.") && (r[!, c] = ifelse.(swap, 3 .- d[:, c], d[:, c]))
		end
		r, swap
	end
	post_hmm, swapped = relabel(draws_hmm)
	by_chain(d, v) = reduce(hcat, [d[d.chain .== c, v] for c in sort(unique(d.chain))])
	interval(x) = round.((mean(x), quantile(x, 0.025), quantile(x, 0.975)); digits = 3)
end;

# ╔═╡ 2319f260-d374-4af5-9c9d-4ec0dddf13a8
md" ### 26.3 State decoding."

# ╔═╡ c0eee571-401d-4a2a-a222-0a541411a18b
let
	f = Figure(; size = (1000, 750))
	for (i, tr) in enumerate(["WSF1 T1", "WSF1 T10"])
		idx = findall(==(tr), ws.SharksexTrackNo)
		P = Matrix(post_hmm[:, ["state1_prob.$t" for t in idx]])
		pm = vec(mean(P; dims = 1))
		ok = findall(t -> !ismissing(ws.Lat[t]), idx)
		ax = Axis(f[1, i]; title = tr, xlabel = "Longitude", ylabel = "Latitude", limits = ((19.415, 19.445), (-34.665, -34.615)))
		lines!(ax, ws.Long[idx[ok]], ws.Lat[idx[ok]]; color = :lightgrey)
		sc = scatter!(ax, ws.Long[idx[ok]], ws.Lat[idx[ok]]; color = pm[ok], colormap = :viridis, colorrange = (0, 1), markersize = 8)
		i == 2 && Colorbar(f[1, 3], sc; label = "State 1 probability")
		h = minute_of_day[idx] ./ 60
		ax2 = Axis(f[2, i]; xlabel = "Time (hours)", ylabel = "State 1 probability", limits = (nothing, (-0.02, 1.02)))
		band!(ax2, h, vec(mapslices(x -> quantile(x, 0.025), P; dims = 1)), vec(mapslices(x -> quantile(x, 0.975), P; dims = 1));
			color = (:steelblue, 0.4))
		lines!(ax2, h, pm; color = :black)
	end
	f
end

# ╔═╡ 2c0cb213-71e0-41b6-99f8-5690c8f0fdf4
md"
Figure 26.6: positions colored by the posterior mean of ``\Pr(z_t = 1 \mid y)``, and those probabilities over time with 95% intervals.
"

# ╔═╡ 05a1b361-1af5-4d67-b3cc-0ed4d1763ea5
md" ### 26.4 Model checking, expansion, and conclusions."

# ╔═╡ 04cccdbf-00ed-4db0-8ac4-dccc11bb198e
let
	S = Matrix(post_hmm[:, filter(startswith("state_sequence."), names(post_hmm))])
	w1 = mean(S .== 1)          # fraction of observations in state 1
	w = [w1, 1 - w1]
	pm(v) = mean(post_hmm[:, v])
	f = Figure(; size = (1000, 400))
	ax1 = Axis(f[1, 1]; title = "Step length state-dependent distributions", xlabel = "Step length (km)", ylabel = "density")
	hist!(ax1, filter(>(0), steplength); bins = 80, normalization = :pdf, color = (:grey, 0.5))
	x = range(0.001, 1; length = 300)
	g = [w[k] .* pm("mixp.$k") .* pdf.(Gamma(pm("shape.$k"), 1 / pm("rate.$k")), x) for k in 1:2]
	lines!(ax1, x, g[1]; color = :orange, label = "state 1")
	lines!(ax1, x, g[2]; color = :steelblue, label = "state 2")
	lines!(ax1, x, g[1] .+ g[2]; color = :black, linestyle = :dash, label = "marginal")
	axislegend(ax1)
	ax2 = Axis(f[1, 2]; title = "Turning angle state-dependent distributions", xlabel = "Turning angle (radians)", ylabel = "density")
	hist!(ax2, filter(>(-π), turnangle); bins = 50, normalization = :pdf, color = (:grey, 0.5))
	a = range(-π, π; length = 300)
	v = [w[k] .* pdf.(VonMises(pm("loc.$k"), pm("kappa.$k")), a) for k in 1:2]
	lines!(ax2, a, v[1]; color = :orange)
	lines!(ax2, a, v[2]; color = :steelblue)
	lines!(ax2, a, v[1] .+ v[2]; color = :black, linestyle = :dash)
	(f, state_weights = round.(w; digits = 3))
end

# ╔═╡ b29e5ddc-206e-438c-bd00-b18858aaf17e
md"
Figure 26.7: the state-dependent distributions at the posterior means, weighted by the fraction of observations in each state in the sampled state sequences. The zero step lengths (point mass ``1 - p_k``) are not shown.
"

# ╔═╡ dd175cab-8888-4b03-8653-8e624e7eb614
let
	R = Matrix(post_hmm[:, filter(startswith("pseudo_residuals."), names(post_hmm))])
	r = vec(mean(R; dims = 1))
	r = r[(r .!= 0) .& isfinite.(r)]
	n = length(r)
	f = Figure(; size = (500, 450))
	ax = Axis(f[1, 1]; title = "Quantile-quantile plot", xlabel = "Theoretical quantiles", ylabel = "Sample quantiles")
	scatter!(ax, quantile.(Normal(), ((1:n) .- 0.5) ./ n), sort(r); color = :black, markersize = 4)
	ablines!(ax, 0, 1; color = :red)
	(f, n = n, sd = std(r))
end

# ╔═╡ b60b06b5-5ea7-4c3f-bdc3-278342c92c4f
md"
Figure 26.8: forecast pseudo-residuals at the posterior means (as in the book's code, the posterior means of the residuals of each draw; the first observation of each track and missing step lengths are left out).
"

# ╔═╡ f0b6e5cc-74c2-432a-ac42-3f66a44cebe5
let
	idx = findall(==("WSF1 T1"), ws.SharksexTrackNo)
	S = Matrix(post_hmm[:, ["state_sequence.$t" for t in idx]])
	decoded = vec(mean(S .== 1; dims = 2))
	# posterior predictive state sequences from the initial distribution and transition matrix
	rng = Xoshiro(26)
	simulated = map(1:nrow(post_hmm)) do s
		d = post_hmm[s, :]
		δ = [d["initial_dist.1"], d["initial_dist.2"]]
		ω = [d["tpm.1.1"] d["tpm.1.2"]; d["tpm.2.1"] d["tpm.2.2"]]
		z = rand(rng) < δ[1] ? 1 : 2
		n1 = z == 1
		for t in 2:length(idx)
			z = rand(rng) < ω[z, 1] ? 1 : 2
			n1 += z == 1
		end
		n1 / length(idx)
	end
	chum = [!ismissing(c) && c == "x" for c in ws.CDB[idx]]
	f = Figure(; size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "Proportion of state 1 observations", ylabel = "Count", title = "WSF1 T1 ($(length(idx)) observations)")
	hist!(ax, decoded; bins = 0:0.02:1, color = (:black, 0.6), label = "State decodings")
	hist!(ax, simulated; bins = 0:0.02:1, color = (:blue, 0.4), label = "Posterior predictive simulations")
	vlines!(ax, 1 - mean(chum); color = :red, label = "No chum")
	axislegend(ax; position = :lt)
	(f, chum = sum(chum), state1_when_chum = round(mean(S[:, chum] .== 1); digits = 3),
		state1_without_chum = round(mean(S[:, .!chum] .== 1); digits = 3))
end

# ╔═╡ ad454257-e26d-4bb0-abff-2f0eaa0c965d
md"
Figure 26.9 for the first track: the proportion of state-1 observations in the sampled state sequences, in sequences simulated from the fitted Markov chain, and the proportion of observations without chumming. The simulations are much more variable than the decodings. In this track almost all observations with chumming nearby are decoded as state 1 (area-restricted movement), against about 57% of the others; notebook 26.03 models this with covariates in the transition probabilities.
"

# ╔═╡ Cell order:
# ╠═a1e44536-1ec4-46de-990c-af77ae47be04
# ╠═b76c575c-aca7-49ae-89bf-9db51a58cd64
# ╠═e5ab24c0-3cf9-4f63-a145-6fc3370523de
# ╟─b3469898-dff6-474b-b636-a3d3338da530
# ╟─87deaa51-baa4-43f7-87b9-eff5271813c5
# ╠═88a91571-a952-4483-9208-4a6f31612ae1
# ╟─0385d09a-0016-4a3e-bb2f-0ffe485dcaaf
# ╠═44bf7510-899c-4957-934a-bf02bfd1e000
# ╠═acf685da-d9e6-4d54-8cc1-a902897a72a3
# ╠═4c304503-66a5-4d15-bbb1-778cb30453a4
# ╠═86c2ff09-37ce-4bb1-8dc5-845b18e33d23
# ╠═c712b87f-15e0-43eb-817f-7de35cdb2438
# ╟─2319f260-d374-4af5-9c9d-4ec0dddf13a8
# ╠═c0eee571-401d-4a2a-a222-0a541411a18b
# ╟─2c0cb213-71e0-41b6-99f8-5690c8f0fdf4
# ╟─05a1b361-1af5-4d67-b3cc-0ed4d1763ea5
# ╠═04cccdbf-00ed-4db0-8ac4-dccc11bb198e
# ╟─b29e5ddc-206e-438c-bd00-b18858aaf17e
# ╠═dd175cab-8888-4b03-8653-8e624e7eb614
# ╟─b60b06b5-5ea7-4c3f-bdc3-278342c92c4f
# ╠═f0b6e5cc-74c2-432a-ac42-3f66a44cebe5
# ╟─ad454257-e26d-4bb0-abff-2f0eaa0c965d
