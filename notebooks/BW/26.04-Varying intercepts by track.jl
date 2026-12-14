### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ e5b9f279-7249-403d-ac21-44ecb4e40d13
using Pkg

# ╔═╡ f5ed324b-3263-4039-8e65-4463e83e8846
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ b327aceb-5471-43b6-a6b9-86cafd9c782d
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ e35c3d03-388f-460a-850b-6ebc0712ba60
md" ## Chapter 26.4 - Model building with latent variables: varying intercepts by track in the transition probabilities."

# ╔═╡ c893cb9f-165e-4c05-9148-aac8568bcee7
md" ##### Set page layout for notebook."

# ╔═╡ 1a8db01b-edba-4e21-a8d9-9cd8dd2ea68f
notebook_layout()

# ╔═╡ 7221d433-e163-4680-b8d0-ede342f74c2c
md"""
The covariate HMM for the white shark movements of notebook 26.03 gets varying intercepts by track in the transition probabilities, with a non-centered parameterization.
"""

# ╔═╡ b3112ada-8e8e-4e96-8003-3bc8eb08c883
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

# ╔═╡ af11b3c1-30f8-47fd-b372-186d4b75610a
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

# ╔═╡ 6e911524-2d10-42ec-b289-fa83f542ceb8
md"
The covariate models have the same label switching as the basic HMM: with the book's initial values, 4 chains of the covariate model had ``\hat{R}`` of 1.7 for ``\mu`` and ``\beta``, and one chain of the varying-intercept model got stuck in warmup. Here all chains start with the same labeling: at the relabeled posterior means of the basic HMM (fitted without generated quantities), with the intercepts at the logits of its off-diagonal transition probabilities and the other coefficients at 0.
"

# ╔═╡ e4238dcf-b3c7-4e98-9ba2-2d3fbab19905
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

# ╔═╡ df742c5c-5756-4939-9c9f-f2e1fbfb657e
begin
	chum = [!ismissing(c) && c == "x" ? 1.0 : 0.0 for c in ws.CDB]
	male = [s[3] == 'M' ? 1.0 : 0.0 for s in ws.SharksexTrackNo]
	# intercept, chum, male, time of day
	covs = hcat(ones(nrow(ws)), chum, male, cos.(2π .* minute_of_day ./ 1440), sin.(2π .* minute_of_day ./ 1440))
	(chum = Int(sum(chum)), male = Int(sum(male)))
end

# ╔═╡ d6492e53-1ea5-4ac6-96b1-63c7620d40b5
md"
### Varying intercepts by track.

The book's `step_turn_hmm_covariates_cre_ncp.stan`: the intercepts of the transition probabilities vary by track, with a non-centered parameterization (the centered one gave divergences, according to the book). The book's code runs 1 chain; 4 are run here, started like the covariate model.
"

# ╔═╡ 4a336023-4aea-478f-aed8-5a3f9bd7f8fd
stan_hmm_cre = "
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
//   random effects(randeff_tpm_raw) in transition probability matrix
//   mean(mu_tpm)/standard deviation(sigma_tpm) for random effects distribution 
//   entries of initial state distribution (initial_dist)

data {
  int<lower=0> Nstates;
  int<lower=0> Tlen;
  array[Tlen] int track_index;
  
  vector[Tlen] steplength;
  vector[Tlen] angle;
  
  int nCovs;
  matrix[Tlen, nCovs] covs;
  int Nsharks;
  array[Tlen] int shark_index;
}

parameters {
  vector<lower=0>[Nstates] mu;
  vector<lower=0>[Nstates] sigma;
  vector<lower=0, upper=1>[Nstates] mixp;
  
  vector[Nstates] xangle;
  vector[Nstates] yangle;
  
  matrix[Nstates*(Nstates-1), nCovs] beta;
  simplex[Nstates] initial_dist;
  
  array[Nstates*(Nstates-1)] vector[Nsharks] randeff_tpm_raw;
  array[Nstates*(Nstates-1)] real mu_tpm;
  array[Nstates*(Nstates-1)] real<lower=0> sigma_tpm;
}

transformed parameters{
  vector[Nstates] shape = mu .* mu ./(sigma .* sigma);
  vector[Nstates] rate = mu ./ (sigma .* sigma);
  vector[Nstates] loc;
  vector[Nstates] kappa;
  for (n in 1:Nstates) {
    loc[n] = atan2(yangle[n], xangle[n]);
    kappa[n] = sqrt(xangle[n]*xangle[n] + yangle[n]*yangle[n]); 
  }
  array[Nstates*(Nstates-1)] vector[Nsharks] randeff_tpm;
  for (n in 1:(Nstates*(Nstates-1))) {
    randeff_tpm[n] = mu_tpm[n] + sigma_tpm[n]*randeff_tpm_raw[n];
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
  for (n in 1:(Nstates*(Nstates -1))) {
    beta[n] ~ normal(0, 1);
  }
  
  for (n in 1:(Nstates*(Nstates-1))) {
    randeff_tpm_raw[n] ~ std_normal();
    mu_tpm[n] ~ normal(-2, 1);
    sigma_tpm[n] ~ normal(0.2, 0.5);
  }

  // derive array of (log-)transition probabilities
  for (t in 1:Tlen) {
    int betarow = 1;
    for (i in 1:Nstates) {
      for (j in 1:Nstates) {
        if(i == j) {
          tpm[t,i,j] = 1;
        } else {
          tpm[t,i,j] = exp(randeff_tpm[betarow, shark_index[t]]+ 
                            beta[betarow]*to_vector(covs[t]));
          betarow = betarow + 1;
        }
      }
    }
    
    for (n in 1:Nstates) {
      log_tpm[t][n] = log(tpm[t][n]/sum(tpm[t][n]));
    }
  }
  
  // transpose
  for (t in 1:Tlen) {
    for (i in 1:Nstates) {
      for (j in 1:Nstates) {
        log_tpm_tr[t,j,i] = log_tpm[t,i,j];
      }
    }
  }

  // likelilhood computation
  for (n in 1:Nstates) {
    lalpha[n] = log(initial_dist[n]);
    if(steplength[1] > 0)
      lalpha[n] = lalpha[n] + log(mixp[n]) +
        gamma_lpdf(steplength[1]| shape[n], rate[n]);
    if(steplength[1]==0)
      lalpha[n] = lalpha[n] + log(1-mixp[n]); 
    if(angle[1] > (-pi())) 
      lalpha[n] = lalpha[n] + von_mises_lpdf(angle[1] | loc[n], kappa[n]);
  }
  
  for (t in 2:Tlen) {
    if(track_index[t]!=track_index[t-1]) {
      for (n in 1:Nstates) {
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
      for (n in 1:Nstates) {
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

# ╔═╡ 55397f65-eefe-4a03-b8d6-ea1ea4fb78d7
begin
	cre_data = (Nstates = 2, Tlen = nrow(ws), track_index, steplength, angle = turnangle, nCovs = 4, covs = covs[:, 2:end],
		Nsharks = length(track_names), shark_index = track_index)
	fit_cre = stan(StanModel("shark_hmm_cre", stan_hmm_cre), Sample(); data = cre_data, seed = 1,
		init = merge(init_states, (beta = zeros(2, 4), mu_tpm = beta0, sigma_tpm = [0.2, 0.2],
			randeff_tpm_raw = [zeros(length(track_names)) for _ in 1:2])))
	filter(r -> startswith(r.name, "beta") || startswith(r.name, "mu") || startswith(r.name, "sigma_tpm"), fit_summary(fit_cre))[:,
		[:name, :Mean, :StdDev, :R_hat, :ESS_bulk]]
end

# ╔═╡ acd9a7af-23f4-4220-a615-afef2b294925
sampler_diagnostics(fit_cre)

# ╔═╡ 18b5466a-6e90-4e83-b3e4-cae5ab00b9e5
md"
No divergences and ``\hat{R}`` about 1. The track intercepts vary considerably (``\sigma_\text{tpm}`` about 1 on the logit scale). The chum effects remain (about -1.0 and 2.3), while the sex effects become small. Here the columns of `beta` are chum, male, cos and sin, and `mu_tpm` holds the intercepts.
"

# ╔═╡ 06daee71-ec14-4b7e-be85-d146523a0b49
let
	d = DataFrame(fit_cre)
	tod = 480:1200
	f = Figure(; size = (1000, 550))
	draws = round.(Int, range(1, nrow(d); length = 300))
	labels = ["ω₁₁(t)", "ω₁₂(t)", "ω₂₁(t)", "ω₂₂(t)"]
	for (row, (who, m)) in enumerate([("Male white shark, no chum", 1.0), ("Female white shark, no chum", 0.0)])
		Label(f[row, 1:4, Top()], who; font = :bold, padding = (0, 0, 5, 0))
		axs = [Axis(f[row, j]; title = labels[j], limits = ((8, 20), (0, 1)), xlabel = row == 2 ? "Time (hours)" : "") for j in 1:4]
		for s in draws
			η = [d[s, "mu_tpm.$r"] .+ d[s, "beta.$r.1"] * 0 .+ d[s, "beta.$r.2"] * m .+
				d[s, "beta.$r.3"] .* cos.(2π .* tod ./ 1440) .+ d[s, "beta.$r.4"] .* sin.(2π .* tod ./ 1440) for r in 1:2]
			ω12, ω21 = logistic.(η[1]), logistic.(η[2])
			for (j, y) in enumerate((1 .- ω12, ω12, ω21, 1 .- ω21))
				lines!(axs[j], tod ./ 60, y; color = (:black, 0.05))
			end
		end
	end
	f
end

# ╔═╡ ab4cf120-9847-4372-a398-bb7187ea373d
md"
Figure 26.10 (without the panel for track WSF1 T1): transition probabilities over the time of day for a male and a female shark without chumming, for 300 posterior draws, with the track intercepts at their population mean `mu_tpm`.
"

# ╔═╡ 28b7da60-5926-42cb-b78c-453e63e7119a
md"
The two states can be read as area-restricted search (short steps, turning angles spread over ``(-\pi, \pi)``) and transit (longer steps, angles near 0). The book gives the mean step lengths as 8 and 22 m per 5 minutes; with steps in km as computed by `moveHMM`, the estimates are about 0.08 and 0.21 km.
"

# ╔═╡ Cell order:
# ╠═e5b9f279-7249-403d-ac21-44ecb4e40d13
# ╠═f5ed324b-3263-4039-8e65-4463e83e8846
# ╠═b327aceb-5471-43b6-a6b9-86cafd9c782d
# ╟─e35c3d03-388f-460a-850b-6ebc0712ba60
# ╟─c893cb9f-165e-4c05-9148-aac8568bcee7
# ╠═1a8db01b-edba-4e21-a8d9-9cd8dd2ea68f
# ╟─7221d433-e163-4680-b8d0-ede342f74c2c
# ╠═b3112ada-8e8e-4e96-8003-3bc8eb08c883
# ╠═af11b3c1-30f8-47fd-b372-186d4b75610a
# ╟─6e911524-2d10-42ec-b289-fa83f542ceb8
# ╠═e4238dcf-b3c7-4e98-9ba2-2d3fbab19905
# ╠═df742c5c-5756-4939-9c9f-f2e1fbfb657e
# ╟─d6492e53-1ea5-4ac6-96b1-63c7620d40b5
# ╠═4a336023-4aea-478f-aed8-5a3f9bd7f8fd
# ╠═55397f65-eefe-4a03-b8d6-ea1ea4fb78d7
# ╠═acd9a7af-23f4-4220-a615-afef2b294925
# ╟─18b5466a-6e90-4e83-b3e4-cae5ab00b9e5
# ╠═06daee71-ec14-4b7e-be85-d146523a0b49
# ╟─ab4cf120-9847-4372-a398-bb7187ea373d
# ╟─28b7da60-5926-42cb-b78c-453e63e7119a
