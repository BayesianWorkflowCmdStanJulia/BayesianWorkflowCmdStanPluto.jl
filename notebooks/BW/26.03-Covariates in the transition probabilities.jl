### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 7deaf17e-3d08-4428-8db8-87a00b5839c8
using Pkg

# ╔═╡ e175988a-23f1-4430-aad4-1c0d107707fc
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ e805c5d9-31de-401d-8e57-cd1cca4ac760
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ f55b610d-587d-410c-b878-afec4b0d5c40
md" ## Chapter 26.4 - Model building with latent variables: covariates in the transition probabilities."

# ╔═╡ 86d008cb-725c-4fbf-ba67-817c13109daa
md" ##### Set page layout for notebook."

# ╔═╡ cbf82086-e642-4ca4-a780-cebbd6f6a350
notebook_layout()

# ╔═╡ bff1644b-e872-430a-9c75-a8e2ea7aa802
md"""
The two-state HMM for the white shark movements is extended: the transition probabilities depend on chumming, sex and time of day.
"""

# ╔═╡ 9100caae-01ce-4ec4-8e60-c5f4b0321d68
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

# ╔═╡ 39908b60-700c-4049-8c51-71a5958e0c69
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

# ╔═╡ c508fce1-b385-4c1a-8d17-78793970643f
md"
The covariate models have the same label switching as the basic HMM: with the book's initial values, 4 chains of the covariate model had ``\hat{R}`` of 1.7 for ``\mu`` and ``\beta``, and one chain of the varying-intercept model got stuck in warmup. Here all chains start with the same labeling: at the relabeled posterior means of the basic HMM (fitted without generated quantities), with the intercepts at the logits of its off-diagonal transition probabilities and the other coefficients at 0.
"

# ╔═╡ 15c17937-fede-4231-bb0e-031647875d82
begin
	m_hmm = StanModel("shark_hmm_model", first(split(stan_hmm, "generated quantities")))
	mu_inits(n; seed = 1) = (rng = Xoshiro(seed); [(mu = sort(rand(rng, 2) .* 0.5),) for _ in 1:n])
	fit_hmm = stan(m_hmm, Sample(); data = hmm_data, seed = 1, init = mu_inits(4))
	init_states, beta0 = let p = posterior_df(fit_hmm)
		swap = p[:, "mu.1"] .> p[:, "mu.2"]
		pick(a, b) = mean(ifelse.(swap, p[:, b], p[:, a]))
		both(v) = [pick("$v.1", "$v.2"), pick("$v.2", "$v.1")]
		ω12, ω21 = pick("tpm.1.2", "tpm.2.1"), pick("tpm.2.1", "tpm.1.2")
		(mu = both("mu"), sigma = both("sigma"), mixp = both("mixp"), xangle = both("xangle"), yangle = both("yangle")),
			log.([ω12, ω21] ./ (1 .- [ω12, ω21]))
	end
end

# ╔═╡ 7810eb91-f84e-40e7-9545-2771d246ead8
md"
### Covariates in the transition probabilities.

The off-diagonal transition probabilities get a multinomial logit link with an intercept, chum, male, ``\cos(2\pi t/1440)`` and ``\sin(2\pi t/1440)``, with ``t`` the minute of the day (local time). The book's code uses only `CDB == \"x\"` for chumming. The Stan program is the book's `step_turn_hmm_covariates.stan` (without generated quantities):
"

# ╔═╡ fa7fd266-e2c6-48b0-b5eb-5f61d0964c6b
stan_hmm_cov = "
//
// This Stan program fits a time-inhomogeneous N-state hidden Markov model
// with state-dependent distributions for step length (>=0)
// and turning angle (-pi, pi)
// 
// Parameters to be estimated: 
//   location(mu)/scale(sigma)/zero point mass(mixp) for 
//     step length distributions
//   xangle/yangle for turning angle distributions
//   coefficients(beta) for covariates in transition probability matrix 
//   entries of initial state distribution (initial_dist)
//

data {
  int<lower=0> Nstates;
  int<lower=0> Tlen;
  array[Tlen] int track_index;
  
  vector[Tlen] steplength;
  vector[Tlen] angle;
  
  int nCovs;
  matrix[Tlen, nCovs+1] covs;

}

parameters {
  vector<lower=0>[Nstates] mu;
  vector<lower=0>[Nstates] sigma;
  vector<lower=0, upper=1>[Nstates] mixp;
  
  vector[Nstates] xangle;
  vector[Nstates] yangle;
  
  matrix[Nstates*(Nstates-1), nCovs+1] beta;
  simplex[Nstates] initial_dist;

}

transformed parameters{
  vector[Nstates] shape = mu .* mu ./(sigma .* sigma);
  vector[Nstates] rate = mu ./ (sigma .* sigma);
  vector[Nstates] loc;
  vector[Nstates] kappa;
  for(n in 1:Nstates){
    loc[n] = atan2(yangle[n], xangle[n]);
    kappa[n] = sqrt(xangle[n]*xangle[n] + yangle[n]*yangle[n]); 
  }
}

model {
  vector[Nstates] lalpha;
  vector[Nstates] lalpha_temp;
  array[Tlen] matrix[Nstates, Nstates] tpm;
  array[Tlen] matrix[Nstates, Nstates] log_tpm;
  array[Tlen] matrix[Nstates, Nstates] log_tpm_tr;
  
  // prior distributions
  mu ~ normal(0.15, 0.05);
  sigma ~ student_t(3, 0, 1);
  xangle ~ normal(0, 1);
  yangle ~ normal(0, 0.5);
  mixp ~ beta(10, 1);
  for(n in 1:(Nstates*(Nstates -1))){
    beta[n] ~ normal(0, 1);
  }


  // derive array of (log-)transition probabilities
  for(t in 1:Tlen){
    int betarow = 1;
    for(i in 1:Nstates){
      for(j in 1:Nstates){
        if(i == j){
          tpm[t,i,j] = 1;
        } else {
          tpm[t,i,j] = exp(beta[betarow]*to_vector(covs[t]));
          betarow = betarow + 1;
        }
      }
    }
    
    for(n in 1:Nstates){
      log_tpm[t][n] = log(tpm[t][n]/sum(tpm[t][n]));
    }
  }
  
  // transpose
  for(t in 1:Tlen){
    for(i in 1:Nstates){
      for(j in 1:Nstates){
        log_tpm_tr[t,j,i] = log_tpm[t,i,j];
      }
    }
  }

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
        lalpha_temp[n] = log_sum_exp(to_vector(log_tpm_tr[t,n]) + lalpha); 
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
";

# ╔═╡ 3652bb22-38dd-46c7-a563-de73c736722c
begin
	chum = [!ismissing(c) && c == "x" ? 1.0 : 0.0 for c in ws.CDB]
	male = [s[3] == 'M' ? 1.0 : 0.0 for s in ws.SharksexTrackNo]
	# intercept, chum, male, time of day
	covs = hcat(ones(nrow(ws)), chum, male, cos.(2π .* minute_of_day ./ 1440), sin.(2π .* minute_of_day ./ 1440))
	(chum = Int(sum(chum)), male = Int(sum(male)))
end

# ╔═╡ c33487c0-dff4-4fcf-b022-8ea84a643ae5
begin
	cov_data = (Nstates = 2, Tlen = nrow(ws), track_index, steplength, angle = turnangle, nCovs = 4, covs)
	fit_cov = stan(StanModel("shark_hmm_cov", stan_hmm_cov), Sample(); data = cov_data, seed = 1, init = merge(init_states, (beta = hcat(beta0, zeros(2, 4)),)))
	filter(r -> startswith(r.name, "beta") || startswith(r.name, "mu["), fit_summary(fit_cov))[:,
		[:name, :Mean, :StdDev, :R_hat, :ESS_bulk]]
end

# ╔═╡ 1f092802-6e78-4a16-b21e-7846c37c4a79
md"
With chains started at the same labeling there is no label switching, and all ``\hat{R}`` are about 1. Row 1 of `beta` is the transition from state 1 (short steps) to state 2, row 2 the transition from state 2 to state 1; the columns are intercept, chum, male, cos and sin. Chumming makes a switch from state 2 to state 1 much more likely (``\beta_{2,2}`` about 2.3) and a switch away from state 1 less likely (``\beta_{1,2}`` about -0.6). The book does not report these coefficients.
"

# ╔═╡ Cell order:
# ╠═7deaf17e-3d08-4428-8db8-87a00b5839c8
# ╠═e175988a-23f1-4430-aad4-1c0d107707fc
# ╠═e805c5d9-31de-401d-8e57-cd1cca4ac760
# ╟─f55b610d-587d-410c-b878-afec4b0d5c40
# ╟─86d008cb-725c-4fbf-ba67-817c13109daa
# ╠═cbf82086-e642-4ca4-a780-cebbd6f6a350
# ╟─bff1644b-e872-430a-9c75-a8e2ea7aa802
# ╠═9100caae-01ce-4ec4-8e60-c5f4b0321d68
# ╠═39908b60-700c-4049-8c51-71a5958e0c69
# ╟─c508fce1-b385-4c1a-8d17-78793970643f
# ╠═15c17937-fede-4231-bb0e-031647875d82
# ╟─7810eb91-f84e-40e7-9545-2771d246ead8
# ╠═fa7fd266-e2c6-48b0-b5eb-5f61d0964c6b
# ╠═3652bb22-38dd-46c7-a563-de73c736722c
# ╠═c33487c0-dff4-4fcf-b022-8ea84a643ae5
# ╟─1f092802-6e78-4a16-b21e-7846c37c4a79
