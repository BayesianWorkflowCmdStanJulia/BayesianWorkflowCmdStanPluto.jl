### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 869dcae8-81d0-4440-b6dc-2d490785834d
using Pkg

# ╔═╡ e1c0fa17-7063-4892-b324-cace3227466d
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 6755ea74-6ba9-467f-aeab-3e239bbc5fb0
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 3bebd220-88b9-4f17-b501-7e4c889bfbd5
md" ## Chapter 26.1-26.2 - Model building with latent variables: a hidden Markov model for white shark movements."

# ╔═╡ 1fc8f472-f59a-473b-920b-4883941aecf1
md" ##### Set page layout for notebook."

# ╔═╡ 70a3d6b5-9344-4200-97df-e45e5fb6b675
notebook_layout()

# ╔═╡ c7d8c3d5-85fc-4027-ad53-5898199b7bcd
md"""
White sharks near Gansbaai, South Africa, were followed by boat and their positions recorded every 5 minutes (Towner et al. 2016). A two-state hidden Markov model (HMM) for step lengths and turning angles is fitted with the forward algorithm. Ordering the step-length means and non-exchangeable priors both fail to resolve label switching; with exchangeable priors, the draws are relabeled after sampling.
"""

# ╔═╡ f51e32a6-2e4d-49ac-bffa-df6c74d900c9
md" ### 26.1 Time series of white shark movements."

# ╔═╡ 783d19f9-88cd-4b94-86b9-c7f5d5f63f7c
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

# ╔═╡ 6956a2b4-4e1d-4d61-82ad-277e2f17a199
md"
Step lengths (km per 5 minutes) and turning angles are computed from the positions as `moveHMM::prepData` does in the book's code. Missing values are coded as -100, which the Stan program skips. The book drops the tracks `WSF9 T4` and `WSF9 T3 B` and step lengths above 1.5 km, leaving 4584 time points in 76 tracks of 14 sharks.
"

# ╔═╡ c541961f-0f35-40ee-a076-bd4451fade92
let
	f = Figure(; size = (900, 450))
	for (i, tr) in enumerate(["WSF1 T1", "WSF1 T10"])
		d = dropmissing(filter(r -> r.SharksexTrackNo == tr, sharks), [:Lat, :Long])
		ax = Axis(f[1, i]; title = tr, xlabel = "Longitude", ylabel = "Latitude", limits = ((19.415, 19.445), (-34.665, -34.615)))
		lines!(ax, d.Long, d.Lat; color = :grey)
		scatter!(ax, d.Long, d.Lat; color = :black, markersize = 6)
	end
	f
end

# ╔═╡ 78239547-9eb2-4f2a-b6b0-a20134bf06e6
md"
Figure 26.1: two tracks of female shark 1 (WSF1). The book's code selects these tracks with `SharksexTrackNo == c(...)`, which in R compares alternating rows, so its figure shows about half of the points. All points are shown here.
"

# ╔═╡ 00727f26-c3ec-4afc-8963-05e6ef6fe4d7
md" ### 26.2 Developing a hidden Markov model."

# ╔═╡ ac0eef53-6005-4011-af3b-03aebc54cd67
md"
The Stan program is the book's `step_turn_hmm.stan`. The forward algorithm restarts at the beginning of each track, with the initial distribution ``\delta``. The generated quantities (state decoding and pseudo-residuals, used in notebook 26.02) are those of the book, but only `state1_prob`, `state_sequence`, `pseudo_residuals` and `llike` are saved; the forward and backward variables are kept local.
"

# ╔═╡ 5cd2310e-1c81-4249-9e43-a30518f01a76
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

# ╔═╡ 8ac4a032-7d11-4a1b-91d9-381c5d687417
begin
	stan_hmm_model = first(split(stan_hmm, "generated quantities"))
	stan_hmm_ordered = replace(stan_hmm_model, "  vector<lower=0>[Nstates] mu;" => "  positive_ordered[Nstates] mu;")
	stan_hmm_nonexch = replace(stan_hmm_model,
		"mu ~ normal(0.15, 0.05);" => "mu[1] ~ normal(0.1, 0.05);\n  mu[2] ~ normal(0.2, 0.05);")
	# the book's initial values: sorted uniform(0, 0.5) step-length means
	mu_inits(n; seed = 1) = (rng = Xoshiro(seed); [(mu = sort(rand(rng, 2) .* 0.5),) for _ in 1:n])
end;

# ╔═╡ 9f8fb046-2b7e-4364-8d15-331d6ea14c24
function chain_densities(fit; title = "")
	d = DataFrame(fit)
	f = Figure(; size = (1000, 300))
	cols = cgrad(:tab10, 10; categorical = true)
	for (i, v) in enumerate(["mu.1", "mu.2", "lp__"])
		ax = Axis(f[1, i]; title = i == 2 ? title * "\n" * v : v, yticklabelsvisible = false)
		for c in sort(unique(d.chain))
			x = d[d.chain .== c, v]
			if std(x) > 0
				k = kde(x)
				lines!(ax, k.x, k.density; color = cols[c])
			end
		end
	end
	f
end

# ╔═╡ 74e9b498-d662-466c-ac18-762cebb9aa3a
md"
#### Ordering the step-length means.

Ten chains of the model with `positive_ordered[Nstates] mu` (only the model block is used for these fits):
"

# ╔═╡ 473cb708-3dbc-40b2-8056-695da771e6d8
begin
	fit_ordered = stan(StanModel("shark_hmm_ordered", stan_hmm_ordered), Sample(); data = hmm_data, seed = 1,
		num_chains = 10, init = mu_inits(10))
	chain_densities(fit_ordered; title = "Ordered means, by chain")
end

# ╔═╡ 52e8f629-1b48-4aab-8b98-3780daa929bd
let
	d = DataFrame(fit_ordered)
	DataFrame(chain = 1:10, mu_1 = [mean(d[d.chain .== c, "mu.1"]) for c in 1:10], mu_2 = [mean(d[d.chain .== c, "mu.2"]) for c in 1:10],
		lp = [mean(d[d.chain .== c, "lp__"]) for c in 1:10])
end

# ╔═╡ 29c5c122-d7d4-485e-b76f-72a2b28c52f9
md"
Figure 26.2 (densities by chain instead of histograms). Chains that get stuck where ``\mu_1 \approx \mu_2`` have a much lower lp__ than the others.
"

# ╔═╡ 172af28b-5da9-406e-afdc-0b893efb38df
md"
#### Non-exchangeable priors for the step-length means.

``\mu_1 \sim \text{normal}^+(0.1, 0.05)`` and ``\mu_2 \sim \text{normal}^+(0.2, 0.05)``, no ordering:
"

# ╔═╡ 94a8c95c-dad5-4ce0-8bdf-5c27ce0d8315
begin
	fit_nonexch = stan(StanModel("shark_hmm_nonexch", stan_hmm_nonexch), Sample(); data = hmm_data, seed = 1,
		num_chains = 10, init = mu_inits(10))
	chain_densities(fit_nonexch; title = "Non-exchangeable priors, by chain")
end

# ╔═╡ ddccd325-1b14-444f-a8f5-18e02fa44977
let
	d = DataFrame(fit_nonexch)
	DataFrame(chain = 1:10, mu_1 = [mean(d[d.chain .== c, "mu.1"]) for c in 1:10], mu_2 = [mean(d[d.chain .== c, "mu.2"]) for c in 1:10],
		lp = [mean(d[d.chain .== c, "lp__"]) for c in 1:10])
end

# ╔═╡ 654bf817-5185-4b5b-aeb5-bc7e626d2676
md"
Figure 26.3: the means are concentrated at two locations, but some chains have ``\mu_1 > \mu_2``. Because the priors are not exchangeable, those chains have a different lp__.
"

# ╔═╡ 56f3e9f4-2c19-4289-8bca-316f94b3fe78
md"
#### Exchangeable priors.

The book's program, ``\mu_k \sim \text{normal}^+(0.15, 0.05)`` for both states, with 4 chains as in the book's code (the text uses 10). Every 4th draw is kept because the generated quantities are long:
"

# ╔═╡ 5440afb5-8319-4267-8652-27bd5bbf8828
begin
	m_hmm = StanModel("shark_hmm", stan_hmm)
	# the generated quantities are long (4 vectors of length 4584); keep every 4th draw
	fit_hmm = stan(m_hmm, Sample(; num_samples = 1000, thin = 4); data = hmm_data, seed = 1, init = mu_inits(4))
	draws_hmm = DataFrame(fit_hmm)
	size(draws_hmm)
end

# ╔═╡ 3bc4bd4c-6fb9-40b8-a875-8f0b4f054f11
filter(r -> r.name in ("mu[1]", "mu[2]", "tpm[1,1]", "tpm[1,2]", "tpm[2,1]", "tpm[2,2]", "lp__"), fit_summary(fit_hmm))[:,
	[:name, :Mean, :StdDev, :R_hat, :ESS_bulk]]

# ╔═╡ bfd13708-1435-4dc8-bbfb-028835c6c481
chain_densities(fit_hmm; title = "Exchangeable priors, by chain")

# ╔═╡ 2320934e-b3d2-4eed-8ef5-e6d3ec3684d2
md"
Figure 26.4. As in the book, ``\hat{R}`` of ``\mu`` and the transition probabilities is large, while ``\hat{R}`` of lp__ is about 1: the chains find the same mode with different state labels.
"

# ╔═╡ 7d12c5e0-b44b-418f-91a1-270190ec112b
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

# ╔═╡ 21846438-a8f3-40c4-afab-2a48af7bfee0
(swapped_draws_per_chain = [sum(swapped[draws_hmm.chain .== c]) for c in 1:4],
	rhat_mu = [rhat(by_chain(post_hmm, "mu.$k")) for k in 1:2],
	rhat_tpm_11 = rhat(by_chain(post_hmm, "tpm.1.1")))

# ╔═╡ 37240233-0212-4994-8d33-bd86d0b773f8
let
	f = Figure(; size = (1000, 350))
	for k in 1:2
		ax = Axis(f[1, k]; title = "mu[$k] (relabeled)", xlabel = "Draw")
		x = by_chain(post_hmm, "mu.$k")
		for c in 1:size(x, 2)
			lines!(ax, x[:, c]; label = "chain $c")
		end
		k == 2 && axislegend(ax; position = :rt)
	end
	f
end

# ╔═╡ 0ba7b072-0403-4c16-b340-00d296461b26
md"
Figure 26.5: trace plots of the relabeled draws. Posterior means and 95% intervals of the transition probability matrix ``\omega`` and the initial distribution ``\delta``:
"

# ╔═╡ 3a81c6b6-6469-4615-8102-e2935f68f1bb
(omega = [interval(post_hmm[:, "tpm.$i.$j"]) for i in 1:2, j in 1:2],
	delta = [interval(post_hmm[:, "initial_dist.$k"]) for k in 1:2],
	mu = [interval(post_hmm[:, "mu.$k"]) for k in 1:2],
	kappa = [interval(post_hmm[:, "kappa.$k"]) for k in 1:2])

# ╔═╡ d53bed0a-78a8-46ed-ba97-8bc80bdc3ea2
md"
Book: ``\omega_{11} = \omega_{22} = 0.96\ (0.95, 0.97)`` and ``\delta = (0.48, 0.52)``. State 1 has short steps (mean ``\mu_1`` about 0.08 km per 5 minutes) and a weak concentration of the turning angles; state 2 has longer steps (about 0.21 km) and angles concentrated around 0.
"

# ╔═╡ Cell order:
# ╠═869dcae8-81d0-4440-b6dc-2d490785834d
# ╠═e1c0fa17-7063-4892-b324-cace3227466d
# ╠═6755ea74-6ba9-467f-aeab-3e239bbc5fb0
# ╟─3bebd220-88b9-4f17-b501-7e4c889bfbd5
# ╟─1fc8f472-f59a-473b-920b-4883941aecf1
# ╠═70a3d6b5-9344-4200-97df-e45e5fb6b675
# ╟─c7d8c3d5-85fc-4027-ad53-5898199b7bcd
# ╟─f51e32a6-2e4d-49ac-bffa-df6c74d900c9
# ╠═783d19f9-88cd-4b94-86b9-c7f5d5f63f7c
# ╟─6956a2b4-4e1d-4d61-82ad-277e2f17a199
# ╠═c541961f-0f35-40ee-a076-bd4451fade92
# ╟─78239547-9eb2-4f2a-b6b0-a20134bf06e6
# ╟─00727f26-c3ec-4afc-8963-05e6ef6fe4d7
# ╟─ac0eef53-6005-4011-af3b-03aebc54cd67
# ╠═5cd2310e-1c81-4249-9e43-a30518f01a76
# ╠═8ac4a032-7d11-4a1b-91d9-381c5d687417
# ╠═9f8fb046-2b7e-4364-8d15-331d6ea14c24
# ╟─74e9b498-d662-466c-ac18-762cebb9aa3a
# ╠═473cb708-3dbc-40b2-8056-695da771e6d8
# ╠═52e8f629-1b48-4aab-8b98-3780daa929bd
# ╟─29c5c122-d7d4-485e-b76f-72a2b28c52f9
# ╟─172af28b-5da9-406e-afdc-0b893efb38df
# ╠═94a8c95c-dad5-4ce0-8bdf-5c27ce0d8315
# ╠═ddccd325-1b14-444f-a8f5-18e02fa44977
# ╟─654bf817-5185-4b5b-aeb5-bc7e626d2676
# ╟─56f3e9f4-2c19-4289-8bca-316f94b3fe78
# ╠═5440afb5-8319-4267-8652-27bd5bbf8828
# ╠═3bc4bd4c-6fb9-40b8-a875-8f0b4f054f11
# ╠═bfd13708-1435-4dc8-bbfb-028835c6c481
# ╟─2320934e-b3d2-4eed-8ef5-e6d3ec3684d2
# ╠═7d12c5e0-b44b-418f-91a1-270190ec112b
# ╠═21846438-a8f3-40c4-afab-2a48af7bfee0
# ╠═37240233-0212-4994-8d33-bd86d0b773f8
# ╟─0ba7b072-0403-4c16-b340-00d296461b26
# ╠═3a81c6b6-6469-4615-8102-e2935f68f1bb
# ╟─d53bed0a-78a8-46ed-ba97-8bc80bdc3ea2
