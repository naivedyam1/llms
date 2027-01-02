#include <bits/stdc++.h>
using namespace std;

const double epsilon = 0.00000001;
const double inf = numeric_limits<double>::infinity();
random_device rd;
mt19937 gen(rd());

//Parameters
vector<vector<vector<vector<double>>>> encoder_head_weights(3, vector<vector<vector<double>>>());
vector<vector<vector<vector<double>>>> decoder_head_weights(3, vector<vector<vector<double>>>());
vector<vector<vector<vector<double>>>> cross_head_weights(3, vector<vector<vector<double>>>());
vector<vector<vector<double>>> Wo;
vector<vector<vector<double>>> FFN_encoder_weights, FFN_decoder_weights;
vector<vector<double>> FFN_encoder_biases, FFN_decoder_biases;
vector<double> linear_bias;
vector<vector<double>> linear_weights;
vector<double> layer_norm_scale, layer_norm_shift;
vector<vector<vector<double>>> adam_m, adam_v, grad, theta;

struct hyperparameters{
    double warmup_length = 4000;
    double d_model = 64;
    double dropout_probability = 0.1;
    double beta1 = 0.9;
    double beta2 = 0.98;
    double alpha = 0.6;
    int beam_size = 4;
};

hyperparameters hp;

//Linear Algebra
vector<double> vec_add(vector<double> a, vector<double> b){
    while(a.size() != b.size()){
        if(a.size() < b.size()) a.push_back(0);
        else a.pop_back();
    }
    for(int i = 0; i < a.size(); i++){
        a[i] += b[i];
    }
    return a;
}

double dot_product(vector<double> a, vector<double> b){
    while(a.size() < b.size()) a.push_back(0.0);
    while(b.size() < a.size()) b.push_back(0.0);
    double ans = 0;
    for(int i = 0; i < a.size(); i++){
        ans += a[i]*b[i];
    }
    return ans;
}

vector<vector<double>> matrix_transpose(vector<vector<double>> m){
    int x = m[0].size(), y = m.size();
    vector<vector<double>> res(x, vector<double>(y));
    for(int i = 0; i < x; i++){
        for(int j = 0; j < y; j++){
            res[i][j] = m[j][i];
        }
    }
    return res;
}

vector<vector<double>> matrix_add(vector<vector<double>> m1, vector<vector<double>> m2){
    if(m1.size() != m2.size() || m1[0].size() != m2[0].size()){
        cout<<"Invalid shapes"<<endl;
        return {{-1}};
    }
    vector<vector<double>> res(m1.size(), vector<double>(m1[0].size(), 0));
    for(int i = 0; i < m1.size(); i++){
        for(int j = 0; j < m2[i].size(); j++){
            res[i][j] = m1[i][j] + m2[i][j];
        }
    }
    return res;
}

vector<vector<double>> mat_scalar_mul(double a, vector<vector<double>> m){
    for(int i = 0; i < m.size(); i++){
        for(int j = 0; j < m[0].size(); j++){
            m[i][j] *= a;
        }
    }
    return m;
}

vector<vector<double>> matmul(vector<vector<double>> a, vector<vector<double>> b){
    if(a[0].size() != b.size()){
        cout<<"Invalid Dimensions. These matrices can't be multiplied."<<endl;
        return {{-1}};
    }
    else{
        vector<vector<double>> ans(a.size(), vector<double>(b[0].size())); 
        for(int i = 0; i < a.size(); i++){
            vector<double> vec = a[i];
            for(int j = 0; j < b[0].size(); j++){
                vector<double> vecb;
                for(int k = 0; k < b.size(); k++){
                    vecb.push_back(b[k][j]);
                }
                double dot = dot_product(vec, vecb);
                ans[i][j] = dot;
            }
        }
        return ans;
    }
}

vector<vector<double>> concat_matrix(vector<vector<double>> a, vector<vector<double>> b){
    if(a.size() != b.size()){
        cout<<"Incompatible sizes for column wise concatenation."<<endl;
        return {{-1}};
    }
    else{
        for(int i = 0; i < a.size(); i++){
            for(int j = 0; j < b[0].size(); j++){
                a[i].push_back(b[i][j]);
            }
        }
        return a;
    }
}


//Attention Mechanism
vector<double> softmax(vector<double> p){
    double mx = *max_element(p.begin(), p.end());
    for(auto& i : p){
        i -= mx;
    }
    vector<double> res;
    for(auto i : p){
        res.push_back(exp(i));
    }
    double sum = accumulate(res.begin(), res.end(), 0);
    for(int i = 0; i < res.size(); i++){
        res[i] /= sum;
    }
    return res;
}

vector<vector<double>> self_attention(vector<vector<double>> X, vector<vector<vector<vector<double>>>> head_weights, int head, bool training){
    vector<vector<double>> Q = matmul(X, head_weights[0][head]);
    vector<vector<double>> K = matmul(X, head_weights[1][head]);
    vector<vector<double>> V = matmul(X, head_weights[2][head]);
    vector<vector<double>> QKT = matmul(Q, matrix_transpose(K));
    int dim = Q[0].size();
    for(int i = 0; i < QKT.size(); i++){
        for(int j = 0; j < QKT[0].size(); j++){
            QKT[i][j] /= sqrt(dim);
        }
    }
    for(int i = 0; i < QKT.size(); i++){
        vector<double> attention_weights = softmax(QKT[i]);
        QKT[i] = attention_weights;
    }
    if(training){
        QKT = dropout(QKT);
    }
    vector<vector<double>> attention_output = matmul(QKT, V);
    return attention_output;
}

vector<vector<double>> cross_attention(vector<vector<double>> X_encoder, vector<vector<double>> X_decoder, vector<vector<vector<vector<double>>>> head_weights, int head, bool training){
    vector<vector<double>> Q = matmul(X_decoder, head_weights[0][head]);
    vector<vector<double>> K = matmul(X_encoder, head_weights[1][head]);
    vector<vector<double>> V = matmul(X_encoder, head_weights[2][head]);
    vector<vector<double>> QKT = matmul(Q, matrix_transpose(K));
    int dim = Q[0].size();
    for(int i = 0; i < QKT.size(); i++){
        for(int j = 0; j < QKT[0].size(); j++){
            QKT[i][j] /= sqrt(dim);
        }
    }
    for(int i = 0; i < QKT.size(); i++){
        vector<double> attention_weights = softmax(QKT[i]);
        QKT[i] = attention_weights;
    }
    if(training){
        QKT = dropout(QKT);
    }
    vector<vector<double>> attention_output = matmul(QKT, V);
    return attention_output;
}

vector<vector<double>> multihead_attention(vector<vector<double>> X, vector<vector<vector<vector<double>>>> head_weights, int head_count, vector<vector<double>> Wo, bool training){
    vector<vector<double>> output = self_attention(X,head_weights, 0, training);
    for(int head = 1; head < head_count; head++){
        output = concat_matrix(output, self_attention(X, head_weights, head, training));
    }
    output = matmul(output, Wo);
    if(training){
        output = dropout(output);
    }
    return output;
}

vector<vector<double>> multihead_cross_attention(vector<vector<double>> X_encoder, vector<vector<double>> X_decoder, vector<vector<vector<vector<double>>>> head_weights, int head_count, vector<vector<double>> Wo, bool training){
    vector<vector<double>> output = cross_attention(X_encoder, X_decoder, head_weights, 0, training);
    for(int head = 1; head < head_count; head++){
        output = concat_matrix(output, cross_attention(X_encoder, X_decoder, head_weights, head, training));
    }
    output = matmul(output, Wo);
    if(training){
        output = dropout(output);
    }
    return output;
}



//Transformer Architecture
double ReLU(double x){
    return max(0.0, x);
}

void process_batch(vector<vector<vector<double>>>& batch){
    size_t mx = 0;
    for(auto &i : batch){
        mx = max(mx, i.size());
    }
    vector<double> pad = vector<double>(batch[0][0].size(), 0);
    for(int i = 0; i < batch.size(); i++){
        while(batch[i].size() < mx){
            batch[i].push_back(pad);
        }
    }
}

vector<vector<double>> dropout(vector<vector<double>> X){
    bernoulli_distribution dist(1-hp.dropout_probability);
    for(int i = 0; i < X.size(); i++){
        for(int j = 0; j < X[0].size(); j++){
            double x = dist(gen)*(1.0/(1.0-hp.dropout_probability));
            X[i][j] *= x;
        }
    }
    return X;
}

vector<vector<double>> positional_encodings(vector<vector<double>> X, bool training){
    for(int i = 0; i < X.size(); i++){
        vector<double> x = X[i];
        for(int j = 0; j < x.size(); j++){
            double theta = double(i)/pow(10000.0, double(2.0*(j/2)/hp.d_model));
            if(j % 2 == 0){
                x[j] = sin(theta);
            }
            else{
                x[j] = cos(theta);
            }
        }
        for(int j = 0; j < x.size(); j++){
            X[i][j] += x[j];
        }
    }
    if(training){
        X = dropout(X);
    }
    return X;
}

vector<double> norm(vector<double> token){
    if(token.empty()){
        cout<<"Got empty token"<<endl;
        return {-1};
    }
    double mean = 0, var = 0;
    for(auto i : token){
        mean += i;
    }
    mean /= token.size();
    for(int i = 0; i < token.size(); i++){
        var += (token[i] - mean)*(token[i] - mean);
    }
    var /= token.size();
    for(int i = 0; i < token.size(); i++){
        token[i] -= mean;
        token[i] /= (sqrt(var + epsilon));
    }
    return token;
}

vector<vector<double>> LayerNorm(vector<vector<double>> token, vector<double> gamma, vector<double> beta){
    for(int i = 0; i < token.size(); i++){
        token[i] = norm(token[i]);
        for(int j = 0; j < token[i].size(); j++){
            token[i][j] *= gamma[j];
            token[i][j] += beta[j];
        }
    }
    return token;
}

vector<vector<double>> sublayer_addition(vector<vector<double>> token, vector<vector<double>> sublayer){
    if(token.size() != sublayer.size() || token[0].size() != sublayer[0].size()){
        cout<<"Incorrect sublayer dimensions"<<endl;
        return {{-1}};
    }
    for(int i = 0; i < token.size(); i++){
        token[i] = vec_add(token[i], sublayer[i]);
    }
    token = LayerNorm(token, layer_norm_scale, layer_norm_shift);
    return token;
}

vector<vector<double>> feed_forward_network(vector<vector<double>> token, vector<vector<vector<double>>> FFN_W, vector<vector<double>> FFN_b){
    vector<vector<double>> W1 = FFN_W[0], W2 = FFN_W[1];
    vector<double> b1 = FFN_b[0], b2 = FFN_b[1];
    vector<vector<double>> output = matmul(token, W1);
    for(int i = 0; i < output.size(); i++){
        for(int j = 0; j < b1.size(); j++){
            output[i][j] += b1[j];
            output[i][j] = ReLU(output[i][j]);
        }
    }
    output = matmul(output, W2);
    for(int i = 0; i < output.size(); i++){
        for(int j = 0; j < b2.size(); j++){
            output[i][j] += b2[j];
        }
    }
    return output;
}

vector<vector<double>> transformer_encoder(vector<vector<double>> X, bool training){
    vector<vector<double>> output = positional_encodings(X, training);
    if(training){
        output = sublayer_addition(output, dropout(multihead_attention(output,encoder_head_weights, 8, Wo[0], training)));
        output = sublayer_addition(output, dropout(feed_forward_network(output, FFN_encoder_weights, FFN_encoder_biases)));
    }
    else{
        output = sublayer_addition(output, multihead_attention(output,encoder_head_weights, 8, Wo[0], training));
        output = sublayer_addition(output, feed_forward_network(output, FFN_encoder_weights, FFN_encoder_biases));
    }
    return output;
}

vector<vector<double>> transformer_decoder(vector<vector<double>> X_decoder, vector<vector<double>> X_encoder, bool training){
    X_encoder = transformer_encoder(X_encoder, training);
    vector<vector<double>> output = positional_encodings(X_decoder, training);
    if(training){
        output = sublayer_addition(output, dropout(multihead_attention(output, decoder_head_weights, 8, Wo[1], training)));
        output = sublayer_addition(output, dropout(multihead_cross_attention(X_encoder, output, cross_head_weights, 8, Wo[2], training)));
        output = sublayer_addition(output, dropout(feed_forward_network(output, FFN_decoder_weights, FFN_decoder_biases)));
    }
    else{
        output = sublayer_addition(output, multihead_attention(output, decoder_head_weights, 8, Wo[1], training));
        output = sublayer_addition(output, multihead_cross_attention(X_encoder, output, cross_head_weights, 8, Wo[2], training));
        output = sublayer_addition(output, feed_forward_network(output, FFN_decoder_weights, FFN_decoder_biases));
    }
    output = matmul(output, linear_weights);
    for(int i = 0; i < output.size(); i++){
        vector<double> v = vec_add(output[i], linear_bias);
        v = softmax(v);
        output[i] = v;
    }
    return output;
}



//Training
double cross_entropy_loss(vector<double> next_token_probablities){
    double loss = 0.0;
    for(auto i : next_token_probablities){
        double l = log(i);
        loss -= l;
    }
    loss /= next_token_probablities.size();
    return loss;    
}

void adam(int i){
    if(i == 0){
        return;
    }
    double eta = pow(hp.d_model, -0.5)*min(pow(i, -0.5), i*pow(hp.warmup_length,-1.5));
    adam_m[i] = matrix_add(mat_scalar_mul(hp.beta1, adam_m[i-1]), mat_scalar_mul(1-hp.beta1, grad[i]));
    vector<vector<double>> g2 = grad[i];
    for(int j = 0; j < g2.size(); j++){
        for(int k = 0; k < g2[0].size(); k++){
            g2[j][k] *= g2[j][k];
        }
    }
    adam_v[i] = matrix_add(mat_scalar_mul(hp.beta2, adam_v[i-1]), mat_scalar_mul(1-hp.beta2, g2));
    vector<vector<double>> m_hat = mat_scalar_mul(1.0/(1.0-pow(hp.beta1, i)), adam_m[i]), v_hat = mat_scalar_mul(1.0/(1.0-pow(hp.beta2, i)), adam_v[i]);
    vector<vector<double>> adam_contri(m_hat.size(), vector<double>(m_hat[0].size()));
    for(int j = 0; j < adam_contri.size(); j++){
        for(int k = 0; k < adam_contri[0].size(); k++){
            adam_contri[j][k] = m_hat[j][k]/(sqrt(v_hat[j][k]) + epsilon);
            adam_contri[j][k] *= eta;
        }
    }
    theta[i] = matrix_add(theta[i-1], mat_scalar_mul(-1.0, adam_contri));
}

double length_penalty(vector<double> token_probability){
    double p_seq = 0;
    for(auto i : token_probability){
        double p = log(i);
        p_seq += p;
    }
    double score = p_seq/pow(((token_probability.size() + 5.0)/6.0), hp.alpha);
    return score; 
}

vector<pair<int,double>> beam(int token_id, map<int, vector<pair<int,double>>> next_token_probabilities){
    //map.first = current token id, map.second = vector of form int, double where int = next token id, double = probability
    //Using id = 0 to denote nothing aka blank token. This gives us first token probabilities. 
    vector<pair<int,double>> prob = next_token_probabilities[token_id]; 
    sort(prob.begin(), prob.end(), [](auto &a, auto&b){
        return a.second > b.second;
    });
    vector<pair<int, double>> res;
    for(int i = 0; i < min(hp.beam_size, int(prob.size())); i++){
        res.push_back(prob[i]);
    }
    return res;
}

vector<pair<vector<int>, vector<double>>> beam_search(map<int, vector<pair<int,double>>> next_token_probabilities, int eos, int mx_len){
    next_token_probabilities[eos] = {{-1, 0.0}};
    vector<pair<int, double>> init = beam(0, next_token_probabilities);
    vector<pair<vector<int>, vector<double>>> prefix(hp.beam_size);
    for(int i = 0; i < hp.beam_size; i++){
        prefix[i] = {{init[i].first}, {init[i].second}};
    }
    int prune = hp.beam_size;
    while(prune){
        vector<vector<pair<int,double>>> candidates(hp.beam_size);
        for(int i = 0; i < hp.beam_size; i++){
            candidates[i] = beam(prefix[i].first.back(), next_token_probabilities);
        }
        vector<vector<double>> scores(hp.beam_size, vector<double>(hp.beam_size));
        for(int i = 0; i < hp.beam_size; i++){
            vector<double> pref_prob = prefix[i].second;
            for(int j = 0; j < hp.beam_size; j++){
                pref_prob.push_back(candidates[i][j].second);
                scores[i][j] = length_penalty(pref_prob);
            }
            pref_prob.pop_back();
        }
        vector<pair<pair<int,int>, double>> sc;
        for(int i = 0; i < hp.beam_size; i++){
            for(int j = 0; j < hp.beam_size; j++){
                sc.push_back({{i,j}, scores[i][j]});
            }
        }
        for(int i = 0; i < hp.beam_size; i++){
            double scr = length_penalty(prefix[i].second);
            sc.push_back({{i,-1}, scr});
        }
        sort(sc.begin(), sc.end(), [](auto& a, auto& b){
            return a.second > b.second;
        });
        vector<pair<vector<int>, vector<double>>> new_prefix;
        for(int i = 0; i < hp.beam_size; i++){
            pair<int,int> idx = sc[i].first;
            vector<int> pref_token = prefix[idx.first].first;
            vector<double> pref_prob = prefix[idx.first].second;
            if(idx.second != -1){
                pref_token.push_back(candidates[idx.first][idx.second].first);
                pref_prob.push_back(candidates[idx.first][idx.second].second);
            }
            if(pref_token.size() == mx_len || pref_token.back() == eos){
                prune--;
            }
            new_prefix.push_back({pref_token, pref_prob});
        }
        prefix = new_prefix;
    }
    return prefix;
}

//Main Program
vector<vector<double>> input_matrix(int x, int y){
    vector<vector<double>> in(x, vector<double>(y));
    for(int i = 0; i < x; i++){
        for(int j = 0; j < y; j++){
            cin>>in[i][j];
        }
    }
    return in;
}

void print_mat(vector<vector<double>> res){
    for(int i = 0; i < res.size(); i++){
        for(int j = 0; j < res[0].size(); j++){
            cout<<res[i][j]<<" ";
        }
        cout<<endl;
    }
}

int main(){
    int x,y;
    cin>>x>>y;
    vector<vector<double>> a = input_matrix(x,y), b = input_matrix(y,x);
    vector<vector<double>> res = matmul(a,b);
    return 0;
}

