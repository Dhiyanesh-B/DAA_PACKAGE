#include <iostream>
#include <vector>
#include <string>
#include <unordered_map>
#include <map>
#include <set>
#include <queue>
#include <cmath>
#include <algorithm>
#include <memory>
#include <limits>
#include <fstream>
#include <sstream>
#include <functional>

using namespace std;

// ============================ TYPE DEFINITIONS ============================

using WordID = int;
using StateID = int;
using TimeIndex = int;
using Score = double;
using PhoneID = int;

const WordID SILENCE_WORD = -1;
const StateID INITIAL_STATE = 0;
const Score LOG_ZERO = -std::numeric_limits<Score>::infinity();

// ============================ DATA STRUCTURES ============================

struct AcousticFeature {
    vector<float> values;
    TimeIndex time_index;
};

struct Hypothesis {
    WordID word_id;
    StateID state_id;
    TimeIndex start_time;
    Score score;
    shared_ptr<Hypothesis> back_ptr;
    PhoneID current_phone; // Added for tree search

    Hypothesis(WordID w, StateID s, TimeIndex t, Score sc, shared_ptr<Hypothesis> bp = nullptr, PhoneID phone = -1)
        : word_id(w), state_id(s), start_time(t), score(sc), back_ptr(bp), current_phone(phone) {}
};

struct WordEndHypothesis {
    WordID word_id;
    TimeIndex end_time;
    Score score;
    TimeIndex start_time;
    WordID predecessor_word;
    shared_ptr<Hypothesis> back_ptr; // Added for backtracing

    WordEndHypothesis(WordID w = -1, TimeIndex et = 0, Score sc = 0.0,
                     TimeIndex st = 0, WordID pw = -1, shared_ptr<Hypothesis> bp = nullptr)
        : word_id(w), end_time(et), score(sc), start_time(st), predecessor_word(pw), back_ptr(bp) {}
};

struct LexiconTree {
    struct Node {
        PhoneID phone;
        WordID word_id; // Only valid for leaf nodes
        vector<shared_ptr<Node>> children;
        vector<StateID> states;

        Node(PhoneID p, WordID wid = -1) : phone(p), word_id(wid) {}
    };

    shared_ptr<Node> root;
    unordered_map<WordID, shared_ptr<Node>> word_end_nodes;

    LexiconTree() : root(make_shared<Node>(-1)) {}
};

// ============================ MODEL INTERFACES ============================

class AcousticModel {
public:
    virtual Score emission_prob(StateID state, const AcousticFeature& feature) const = 0;
    virtual Score transition_prob(StateID from, StateID to, WordID word) const = 0;
    virtual int num_states(WordID word) const = 0;
    virtual StateID get_initial_state(WordID word) const = 0;
    virtual StateID get_final_state(WordID word) const = 0;
    virtual ~AcousticModel() = default;
};

class LanguageModel {
public:
    virtual Score word_prob(WordID word, const vector<WordID>& history) const = 0;
    virtual int context_size() const = 0;
    virtual ~LanguageModel() = default;
};

class Lexicon {
public:
    virtual vector<PhoneID> get_pronunciation(WordID word) const = 0;
    virtual WordID get_word_from_phone_sequence(const vector<PhoneID>& phones) const = 0;
    virtual vector<WordID> get_all_words() const = 0;
    virtual bool is_word_end(StateID state, WordID word) const = 0;
    virtual ~Lexicon() = default;
};

// ============================ CORE DP SEARCH ============================

class DPSearch {
protected:
    const AcousticModel& am_;
    const LanguageModel& lm_;
    const Lexicon& lex_;

    Score acoustic_beam_;
    Score lm_beam_;
    size_t max_hyps_per_frame_;

    vector<vector<shared_ptr<Hypothesis>>> active_hyps_;
    vector<map<pair<WordID, WordID>, WordEndHypothesis>> word_end_hyps_;

public:
    DPSearch(const AcousticModel& am, const LanguageModel& lm, const Lexicon& lex,
             Score acoustic_beam = 100.0, Score lm_beam = 100.0, size_t max_hyps = 10000)
        : am_(am), lm_(lm), lex_(lex),
          acoustic_beam_(acoustic_beam), lm_beam_(lm_beam), max_hyps_per_frame_(max_hyps) {}

    virtual vector<WordID> decode(const vector<AcousticFeature>& features) = 0;

protected:
    void prune_hyps(vector<shared_ptr<Hypothesis>>& hyps, TimeIndex t) {
        if (hyps.empty()) return;

        // Find best score
        Score best_score = LOG_ZERO;
        for (const auto& hyp : hyps) {
            if (hyp->score > best_score) best_score = hyp->score;
        }

        // Prune based on acoustic beam
        auto it = remove_if(hyps.begin(), hyps.end(),
            [&](const shared_ptr<Hypothesis>& hyp) {
                return hyp->score < best_score - acoustic_beam_;
            });
        hyps.erase(it, hyps.end());

        // Histogram pruning - limit number of hypotheses
        if (hyps.size() > max_hyps_per_frame_) {
            partial_sort(hyps.begin(), hyps.begin() + max_hyps_per_frame_, hyps.end(),
                [](const shared_ptr<Hypothesis>& a, const shared_ptr<Hypothesis>& b) {
                    return a->score > b->score;
                });
            hyps.resize(max_hyps_per_frame_);
        }
    }
};

// ============================ LINEAR LEXICON SEARCH ============================

class LinearLexiconSearch : public DPSearch {
public:
    LinearLexiconSearch(const AcousticModel& am, const LanguageModel& lm, const Lexicon& lex,
                       Score acoustic_beam = 100.0, Score lm_beam = 100.0, size_t max_hyps = 10000)
        : DPSearch(am, lm, lex, acoustic_beam, lm_beam, max_hyps) {}

    vector<WordID> decode(const vector<AcousticFeature>& features) override {
        active_hyps_.resize(features.size() + 1);
        word_end_hyps_.resize(features.size() + 1);

        // Initialize with silence at beginning
        auto initial_hyp = make_shared<Hypothesis>(SILENCE_WORD, INITIAL_STATE, 0, 0.0);
        active_hyps_[0].push_back(initial_hyp);

        // Process each frame
        for (TimeIndex t = 0; t < features.size(); ++t) {
            process_frame(t, features[t]);
        }

        // Find best path
        return find_best_path(features.size());
    }

private:
    void process_frame(TimeIndex t, const AcousticFeature& feature) {
        vector<shared_ptr<Hypothesis>> new_hyps;

        // Process each active hypothesis
        for (const auto& hyp : active_hyps_[t]) {
            extend_hypothesis(hyp, t, feature, new_hyps);
        }

        // Process word endings and start new words
        process_word_endings(t, new_hyps);

        // Prune and store new hypotheses
        prune_hyps(new_hyps, t);
        active_hyps_[t + 1] = move(new_hyps);
    }

    void extend_hypothesis(const shared_ptr<Hypothesis>& hyp, TimeIndex t,
                          const AcousticFeature& feature, vector<shared_ptr<Hypothesis>>& new_hyps) {
        WordID word = hyp->word_id;
        StateID state = hyp->state_id;

        // Check if this is a word end state
        if (am_.get_final_state(word) == state) {
            // Store word end hypothesis
            word_end_hyps_[t][{word, SILENCE_WORD}] = WordEndHypothesis(
                word, t, hyp->score, hyp->start_time, SILENCE_WORD, hyp);
            return;
        }

        // Extend within the same word
        for (StateID next_state = 0; next_state < am_.num_states(word); ++next_state) {
            Score trans_score = am_.transition_prob(state, next_state, word);
            Score emit_score = am_.emission_prob(next_state, feature);
            Score new_score = hyp->score + trans_score + emit_score;

            auto new_hyp = make_shared<Hypothesis>(word, next_state, hyp->start_time, new_score, hyp);
            new_hyps.push_back(new_hyp);
        }
    }

    void process_word_endings(TimeIndex t, vector<shared_ptr<Hypothesis>>& new_hyps) {
        // For each word end hypothesis, start new words
        for (const auto& entry : word_end_hyps_[t]) {
            const WordEndHypothesis& we_hyp = entry.second;

            // Start new words from this end point
            for (WordID new_word : lex_.get_all_words()) {
                Score lm_score = lm_.word_prob(new_word, {we_hyp.word_id});
                Score new_score = we_hyp.score + lm_score;

                StateID init_state = am_.get_initial_state(new_word);
                auto new_hyp = make_shared<Hypothesis>(new_word, init_state, t, new_score, we_hyp.back_ptr);
                new_hyps.push_back(new_hyp);
            }
        }
    }

    vector<WordID> find_best_path(TimeIndex final_time) {
        // Find best hypothesis at the end
        if (active_hyps_[final_time].empty()) return {};

        auto best_hyp = *max_element(active_hyps_[final_time].begin(), active_hyps_[final_time].end(),
            [](const shared_ptr<Hypothesis>& a, const shared_ptr<Hypothesis>& b) {
                return a->score < b->score;
            });

        // Trace back to get word sequence
        vector<WordID> word_sequence;
        auto current = best_hyp;

        while (current) {
            if (current->word_id != SILENCE_WORD) {
                word_sequence.push_back(current->word_id);
            }
            current = current->back_ptr;
        }

        reverse(word_sequence.begin(), word_sequence.end());
        return word_sequence;
    }
};

// ============================ TREE LEXICON SEARCH ============================

class TreeLexiconSearch : public DPSearch {
private:
    LexiconTree tree_;
    unordered_map<WordID, vector<shared_ptr<LexiconTree::Node>>> word_to_nodes_;
    vector<map<pair<shared_ptr<LexiconTree::Node>, WordID>, WordEndHypothesis>> tree_word_end_hyps_;

public:
    TreeLexiconSearch(const AcousticModel& am, const LanguageModel& lm, const Lexicon& lex,
                     Score acoustic_beam = 100.0, Score lm_beam = 100.0, size_t max_hyps = 10000)
        : DPSearch(am, lm, lex, acoustic_beam, lm_beam, max_hyps) {
        build_lexicon_tree();
    }

    vector<WordID> decode(const vector<AcousticFeature>& features) override {
        active_hyps_.resize(features.size() + 1);
        tree_word_end_hyps_.resize(features.size() + 1);

        // Initialize with silence at beginning
        auto initial_hyp = make_shared<Hypothesis>(SILENCE_WORD, INITIAL_STATE, 0, 0.0);
        active_hyps_[0].push_back(initial_hyp);

        // Process each frame
        for (TimeIndex t = 0; t < features.size(); ++t) {
            process_frame_tree(t, features[t]);
        }

        // Find best path
        return find_best_path_tree(features.size());
    }

private:
    void process_frame_tree(TimeIndex t, const AcousticFeature& feature) {
        vector<shared_ptr<Hypothesis>> new_hyps;

        // Process each active hypothesis
        for (const auto& hyp : active_hyps_[t]) {
            if (hyp->word_id == SILENCE_WORD) {
                // Start new words from silence
                start_new_word_from_silence(hyp, t, new_hyps);
            } else {
                // Continue in current word
                extend_hypothesis_tree(hyp, t, feature, new_hyps);
            }
        }

        // Process word endings from tree
        process_tree_word_endings(t, new_hyps);

        // Prune and store new hypotheses
        prune_hyps(new_hyps, t);
        active_hyps_[t + 1] = move(new_hyps);
    }

    void start_new_word_from_silence(const shared_ptr<Hypothesis>& hyp, TimeIndex t,
                                    vector<shared_ptr<Hypothesis>>& new_hyps) {
        // From silence, start any word by going to its first phone
        for (WordID word : lex_.get_all_words()) {
            auto pronunciation = lex_.get_pronunciation(word);
            if (pronunciation.empty()) continue;

            PhoneID first_phone = pronunciation[0];
            // Find the tree node for this first phone
            auto current_node = find_node_by_phone(tree_.root, first_phone);

            if (current_node) {
                Score lm_score = lm_.word_prob(word, {SILENCE_WORD});
                Score new_score = hyp->score + lm_score;

                StateID init_state = am_.get_initial_state(word);
                auto new_hyp = make_shared<Hypothesis>(word, init_state, t, new_score, hyp, first_phone);
                new_hyps.push_back(new_hyp);
            }
        }
    }

    void extend_hypothesis_tree(const shared_ptr<Hypothesis>& hyp, TimeIndex t,
                               const AcousticFeature& feature, vector<shared_ptr<Hypothesis>>& new_hyps) {
        WordID word = hyp->word_id;
        StateID state = hyp->state_id;
        PhoneID current_phone = hyp->current_phone;

        // Check if this is a word end state
        if (am_.get_final_state(word) == state) {
            // Store word end hypothesis in tree
            auto pronunciation = lex_.get_pronunciation(word);
            if (!pronunciation.empty()) {
                auto end_node = tree_.word_end_nodes[word];
                tree_word_end_hyps_[t][{end_node, SILENCE_WORD}] = WordEndHypothesis(
                    word, t, hyp->score, hyp->start_time, SILENCE_WORD, hyp);
            }
            return;
        }

        // Extend within the same word
        for (StateID next_state = 0; next_state < am_.num_states(word); ++next_state) {
            Score trans_score = am_.transition_prob(state, next_state, word);
            Score emit_score = am_.emission_prob(next_state, feature);
            Score new_score = hyp->score + trans_score + emit_score;

            auto new_hyp = make_shared<Hypothesis>(word, next_state, hyp->start_time, new_score, hyp, current_phone);
            new_hyps.push_back(new_hyp);
        }

        // Also try to advance to next phone in the pronunciation
        auto pronunciation = lex_.get_pronunciation(word);
        size_t phone_index = find_phone_index(pronunciation, current_phone);
        if (phone_index + 1 < pronunciation.size()) {
            PhoneID next_phone = pronunciation[phone_index + 1];
            // Find next node in tree
            auto current_node = find_node_by_phone_path(tree_.root, pronunciation, phone_index + 1);
            if (current_node) {
                StateID init_state = am_.get_initial_state(word);
                auto new_hyp = make_shared<Hypothesis>(word, init_state, hyp->start_time, hyp->score, hyp, next_phone);
                new_hyps.push_back(new_hyp);
            }
        }
    }

    void process_tree_word_endings(TimeIndex t, vector<shared_ptr<Hypothesis>>& new_hyps) {
        // For each word end hypothesis in the tree, start new words
        for (const auto& entry : tree_word_end_hyps_[t]) {
            const WordEndHypothesis& we_hyp = entry.second;

            // Start new words from this end point
            for (WordID new_word : lex_.get_all_words()) {
                Score lm_score = lm_.word_prob(new_word, {we_hyp.word_id});
                Score new_score = we_hyp.score + lm_score;

                auto pronunciation = lex_.get_pronunciation(new_word);
                if (!pronunciation.empty()) {
                    PhoneID first_phone = pronunciation[0];
                    auto first_node = find_node_by_phone(tree_.root, first_phone);

                    if (first_node) {
                        StateID init_state = am_.get_initial_state(new_word);
                        auto new_hyp = make_shared<Hypothesis>(new_word, init_state, t, new_score, we_hyp.back_ptr, first_phone);
                        new_hyps.push_back(new_hyp);
                    }
                }
            }
        }
    }

    shared_ptr<LexiconTree::Node> find_node_by_phone(shared_ptr<LexiconTree::Node> node, PhoneID phone) {
        if (!node) return nullptr;
        if (node->phone == phone) return node;

        for (const auto& child : node->children) {
            auto result = find_node_by_phone(child, phone);
            if (result) return result;
        }
        return nullptr;
    }

    shared_ptr<LexiconTree::Node> find_node_by_phone_path(shared_ptr<LexiconTree::Node> root_node,
                                                         const vector<PhoneID>& pronunciation, size_t index) {
        if (index >= pronunciation.size() || !root_node) return nullptr;

        PhoneID target_phone = pronunciation[index];
        auto current = root_node;

        for (size_t i = 0; i <= index; ++i) {
            bool found = false;
            for (const auto& child : current->children) {
                if (child->phone == pronunciation[i]) {
                    current = child;
                    found = true;
                    break;
                }
            }
            if (!found) return nullptr;
        }
        return current;
    }

    size_t find_phone_index(const vector<PhoneID>& pronunciation, PhoneID phone) {
        for (size_t i = 0; i < pronunciation.size(); ++i) {
            if (pronunciation[i] == phone) return i;
        }
        return pronunciation.size();
    }

    vector<WordID> find_best_path_tree(TimeIndex final_time) {
        // Find best hypothesis at the end
        if (active_hyps_[final_time].empty()) return {};

        auto best_hyp = *max_element(active_hyps_[final_time].begin(), active_hyps_[final_time].end(),
            [](const shared_ptr<Hypothesis>& a, const shared_ptr<Hypothesis>& b) {
                return a->score < b->score;
            });

        // Trace back to get word sequence
        vector<WordID> word_sequence;
        auto current = best_hyp;

        while (current) {
            if (current->word_id != SILENCE_WORD) {
                word_sequence.push_back(current->word_id);
            }
            current = current->back_ptr;
        }

        reverse(word_sequence.begin(), word_sequence.end());
        return word_sequence;
    }

    void build_lexicon_tree() {
        // Build a prefix tree from the lexicon
        for (WordID word : lex_.get_all_words()) {
            auto pronunciation = lex_.get_pronunciation(word);
            auto current = tree_.root;

            for (PhoneID phone : pronunciation) {
                // Find or create child node with this phone
                auto it = find_if(current->children.begin(), current->children.end(),
                    [phone](const shared_ptr<LexiconTree::Node>& node) {
                        return node->phone == phone;
                    });

                if (it == current->children.end()) {
                    auto new_node = make_shared<LexiconTree::Node>(phone);
                    current->children.push_back(new_node);
                    current = new_node;
                } else {
                    current = *it;
                }
            }

            // Mark as word end
            current->word_id = word;
            tree_.word_end_nodes[word] = current;
            word_to_nodes_[word].push_back(current);
        }
    }
};

// ============================ LANGUAGE MODEL LOOKAHEAD ============================

class LMLookahead {
private:
    const LanguageModel& lm_;
    const LexiconTree& tree_;
    unordered_map<shared_ptr<LexiconTree::Node>, Score> node_scores_;

public:
    LMLookahead(const LanguageModel& lm, const LexiconTree& tree) : lm_(lm), tree_(tree) {
        precompute_node_scores();
    }

    Score get_node_score(shared_ptr<LexiconTree::Node> node, WordID predecessor) const {
        // Get maximum LM probability for words reachable from this node
        auto it = node_scores_.find(node);
        if (it != node_scores_.end()) {
            return it->second;
        }
        return LOG_ZERO;
    }

private:
    void precompute_node_scores() {
        // Precompute maximum LM scores for all nodes in the tree
        precompute_node_scores_recursive(tree_.root, {});
    }

    void precompute_node_scores_recursive(shared_ptr<LexiconTree::Node> node,
                                         const vector<WordID>& history) {
        if (!node) return;

        // For leaf nodes, compute actual LM probability
        if (node->word_id != -1) {
            Score score = lm_.word_prob(node->word_id, history);
            node_scores_[node] = score;
        } else {
            // For internal nodes, compute maximum over all reachable words
            Score max_score = LOG_ZERO;
            for (const auto& child : node->children) {
                precompute_node_scores_recursive(child, history);
                max_score = max(max_score, node_scores_[child]);
            }
            node_scores_[node] = max_score;
        }
    }
};

// ============================ WORD GRAPH GENERATION ============================

class WordGraph {
private:
    struct WordGraphEdge;

    struct WordGraphNode {
        TimeIndex time;
        Score score;
        vector<WordGraphEdge*> incoming_edges;
    };

    struct WordGraphEdge {
        WordID word;
        TimeIndex start_time;
        TimeIndex end_time;
        Score acoustic_score;
        Score lm_score;
        WordGraphNode* from_node;
        WordGraphNode* to_node;
    };

    vector<unique_ptr<WordGraphNode>> nodes_;
    vector<unique_ptr<WordGraphEdge>> edges_;
    WordGraphNode* start_node_;
    WordGraphNode* end_node_;

public:
    WordGraph() {
        start_node_ = add_node(0, 0.0);
        end_node_ = nullptr;
    }

    void add_word_hypothesis(WordID word, TimeIndex start_time, TimeIndex end_time,
                            Score acoustic_score, Score lm_score, WordGraphNode* from_node) {
        Score total_score = from_node->score + acoustic_score + lm_score;
        WordGraphNode* to_node = add_node(end_time, total_score);

        auto edge = make_unique<WordGraphEdge>();
        edge->word = word;
        edge->start_time = start_time;
        edge->end_time = end_time;
        edge->acoustic_score = acoustic_score;
        edge->lm_score = lm_score;
        edge->from_node = from_node;
        edge->to_node = to_node;

        to_node->incoming_edges.push_back(edge.get());
        edges_.push_back(move(edge));
    }

    vector<vector<WordID>> get_n_best_paths(int n) {
        // Implement A* search or similar to find n best paths
        return {}; // Placeholder
    }

private:
    WordGraphNode* add_node(TimeIndex time, Score score) {
        auto node = make_unique<WordGraphNode>();
        node->time = time;
        node->score = score;
        nodes_.push_back(move(node));
        return nodes_.back().get();
    }
};

// ============================ DUMMY IMPLEMENTATIONS ============================

class DummyAcousticModel : public AcousticModel {
public:
    Score emission_prob(StateID state, const AcousticFeature& feature) const override {
        // Simple acoustic model: better scores for earlier states
        return log(0.1 * (3 - state));
    }

    Score transition_prob(StateID from, StateID to, WordID word) const override {
        // Simple transition model
        if (to == from + 1) return log(0.8);  // Forward transition
        if (to == from) return log(0.1);      // Self-loop
        return log(0.01);                     // Skip
    }

    int num_states(WordID word) const override {
        return 3; // 3 states per word
    }

    StateID get_initial_state(WordID word) const override {
        return 0;
    }

    StateID get_final_state(WordID word) const override {
        return 2;
    }
};

class DummyLanguageModel : public LanguageModel {
public:
    Score word_prob(WordID word, const vector<WordID>& history) const override {
        // Simple LM: better probability for word sequences 1-2-3-4-5
        if (history.empty()) return log(0.2);

        WordID prev = history.back();
        if ((prev == 1 && word == 2) || (prev == 2 && word == 3) ||
            (prev == 3 && word == 4) || (prev == 4 && word == 5)) {
            return log(0.4);
        }
        return log(0.05);
    }

    int context_size() const override {
        return 1; // Unigram + bigram
    }
};

class DummyLexicon : public Lexicon {
public:
    vector<PhoneID> get_pronunciation(WordID word) const override {
        // Different pronunciation lengths for different words
        switch (word) {
            case 1: return {1, 2};      // "the"
            case 2: return {3, 4, 5};   // "cat"
            case 3: return {6, 7};      // "sat"
            case 4: return {8, 9, 10};  // "mat"
            case 5: return {11};        // "on"
            default: return {1, 2, 3};
        }
    }

    WordID get_word_from_phone_sequence(const vector<PhoneID>& phones) const override {
        // Simple mapping
        if (phones.size() == 2 && phones[0] == 1 && phones[1] == 2) return 1;
        if (phones.size() == 3 && phones[0] == 3 && phones[1] == 4 && phones[2] == 5) return 2;
        return 0;
    }

    vector<WordID> get_all_words() const override {
        return {1, 2, 3, 4, 5}; // Dummy word list
    }

    bool is_word_end(StateID state, WordID word) const override {
        return state == 2; // Last state is word end
    }
};

// Simple word ID to string mapping for output
string word_id_to_string(WordID id) {
    switch (id) {
        case 1: return "the";
        case 2: return "cat";
        case 3: return "sat";
        case 4: return "mat";
        case 5: return "on";
        default: return "unknown";
    }
}

// ============================ MAIN DECODER CLASS ============================

class SpeechRecognizer {
private:
    unique_ptr<AcousticModel> acoustic_model_;
    unique_ptr<LanguageModel> language_model_;
    unique_ptr<Lexicon> lexicon_;
    unique_ptr<DPSearch> decoder_;
    bool use_tree_lexicon_;

public:
    SpeechRecognizer(bool use_tree = true) : use_tree_lexicon_(use_tree) {}

    void load_models() {
        // Create dummy models
        acoustic_model_ = make_unique<DummyAcousticModel>();
        language_model_ = make_unique<DummyLanguageModel>();
        lexicon_ = make_unique<DummyLexicon>();

        if (use_tree_lexicon_) {
            decoder_ = make_unique<TreeLexiconSearch>(
                *acoustic_model_, *language_model_, *lexicon_);
        } else {
            decoder_ = make_unique<LinearLexiconSearch>(
                *acoustic_model_, *language_model_, *lexicon_);
        }
    }

    vector<WordID> recognize(const vector<AcousticFeature>& features) {
        return decoder_->decode(features);
    }

    WordGraph generate_word_graph(const vector<AcousticFeature>& features) {
        // Implementation would extend the decoder to store multiple hypotheses
        return WordGraph(); // Placeholder
    }
};

// ============================ MAIN FUNCTION ============================

int main() {
    cout << "Speech Recognition System based on Dynamic Programming Search" << endl;
    cout << "=============================================================" << endl;

    // Create recognizer with tree lexicon
    SpeechRecognizer recognizer(true);

    // Load models
    recognizer.load_models();

    // Simulate feature extraction (in a real system, these would come from audio processing)
    vector<AcousticFeature> features(50); // 50 frames of features

    // Fill features with dummy data
    for (size_t i = 0; i < features.size(); ++i) {
        features[i].time_index = i;
        // Create dummy feature vectors
        features[i].values.resize(13, static_cast<float>(sin(i * 0.1) + 1.0));
    }

    cout << "Processing " << features.size() << " frames..." << endl;

    // Perform recognition
    auto result = recognizer.recognize(features);

    cout << "Recognition result: ";
    if (result.empty()) {
        cout << "[No words recognized]" << endl;
    } else {
        for (size_t i = 0; i < result.size(); ++i) {
            cout << "\"" << word_id_to_string(result[i]) << "\" (" << result[i] << ")";
            if (i < result.size() - 1) cout << " -> ";
        }
        cout << endl;
        cout << "Total words recognized: " << result.size() << endl;
    }

    // Generate word graph
    WordGraph word_graph = recognizer.generate_word_graph(features);
    cout << "Word graph generated with " << word_graph.get_n_best_paths(5).size() << " paths" << endl;

    return 0;
}
