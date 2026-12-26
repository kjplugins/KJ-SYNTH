#include <JuceHeader.h>

struct SampleData {
    juce::AudioBuffer<float> original, tail;   // tail = generated continuation
    double rate = 44100.0, tune = 1.0;
    int join = 0, fade = 1;
};

static double detectPitch (const float* x, int n, double sr) {
    const int W = 4096, lo = int (sr / 2000.0), hi = int (sr / 30.0);
    if (n < W + hi) return 0.0;
    const float* p = x + juce::jmin (n - W - hi, int (sr * 0.05));
    std::vector<double> d (size_t (hi + 1), 1.0);
    double sum = 0.0;
    for (int lag = 1; lag <= hi; ++lag) {                 // YIN difference function
        double v = 0.0;
        for (int i = 0; i < W; ++i) { double e = p[i] - p[i + lag]; v += e * e; }
        sum += v;
        d[size_t (lag)] = sum > 0 ? v * lag / sum : 1.0;
    }
    for (int lag = juce::jmax (2, lo); lag < hi; ++lag)
        if (d[size_t (lag)] < 0.15) {
            while (lag + 1 < hi && d[size_t (lag + 1)] < d[size_t (lag)]) ++lag;
            return sr / lag;
        }
    return 0.0;
}

// Chord mode: resynthesise frame by frame while sweeping the recording, so its movement carries on
static void moving (const juce::AudioBuffer<float>& in, int end, juce::AudioBuffer<float>& out) {
    const int order = 13, N = 1 << order, H = N / 4, T = 1 << 19;
    juce::dsp::FFT fft (order);
    out.setSize (in.getNumChannels(), T); out.clear();
    const int last = juce::jmax (0, end - N), first = last * 2 / 5, span = juce::jmax (1, last - first);
    for (int c = 0; c < in.getNumChannels(); ++c) {
        juce::Random rng (99);
        for (int h = 0; h < T; h += H) {
            const int q = (h + span) % (2 * span), at = first + (q < span ? q : 2 * span - q);
            std::vector<float> f (size_t (2 * N), 0.0f);
            auto win = [] (int i) { return 0.5f - 0.5f * std::cos (juce::MathConstants<float>::twoPi * i / N); };
            for (int i = 0; i < N && at + i < end; ++i) f[size_t (i)] = in.getSample (c, at + i) * win (i);
            fft.performRealOnlyForwardTransform (f.data());
            for (int k = 1; k < N / 2; ++k) {
                const float m = std::hypot (f[size_t (2 * k)], f[size_t (2 * k + 1)]);
                const float ph = rng.nextFloat() * juce::MathConstants<float>::twoPi;
                f[size_t (2 * k)] = m * std::cos (ph); f[size_t (2 * k + 1)] = m * std::sin (ph);
            }
            fft.performRealOnlyInverseTransform (f.data());
            for (int i = 0; i < N; ++i) out.addSample (c, (h + i) % T, f[size_t (i)] * win (i));
        }
        const float want = in.getRMSLevel (c, first, end - first), have = out.getRMSLevel (c, 0, T);
        if (have > 0) out.applyGain (c, 0, T, want / have);
    }
}

static std::shared_ptr<SampleData> analyse (juce::AudioBuffer<float> in, double sr, bool chord) {
    auto s = std::make_shared<SampleData>();
    const int n = in.getNumSamples(), ch = in.getNumChannels(), block = 1024;
    s->rate = sr;

    float peak = 0.0f;
    for (int i = 0; i + block <= n; i += block) peak = juce::jmax (peak, in.getRMSLevel (0, i, block));
    int end = n;                                          // last point that is still loud
    for (int i = (n / block - 1) * block; i >= 0; i -= block)
        if (in.getRMSLevel (0, i, block) > peak * 0.25f) { end = i + block; break; }

    s->fade = juce::jlimit (1, juce::jmax (1, end / 3), int (sr * 0.15));
    s->join = juce::jmax (0, end - s->fade);

    const double f0 = detectPitch (in.getReadPointer (0), n, sr);
    if (f0 > 0) {                                         // move to the nearest C
        const double c0 = 16.351597831;
        const double nearest = c0 * std::pow (2.0, std::round (std::log2 (f0 / c0)));
        s->tune = nearest / f0;
    }

    // Spectral continuation: keep the tail's spectrum, give it new phases
    const int aOrder = 15, A = 1 << aOrder, tOrder = 18, T = 1 << tOrder;
    juce::dsp::FFT af (aOrder), tf (tOrder);
    s->tail.setSize (ch, T);
    const int len = juce::jmin (A, end), start = end - len;

    for (int c = 0; c < ch; ++c) {
        std::vector<float> a (size_t (2 * A), 0.0f), t (size_t (2 * T), 0.0f);
        for (int i = 0; i < len; ++i)
            a[size_t (i)] = in.getSample (c, start + i)
                            * (0.5f - 0.5f * std::cos (juce::MathConstants<float>::twoPi * i / len));
        af.performRealOnlyForwardTransform (a.data());

        juce::Random rng (1234);                          // same phases on both sides
        for (int k = 1; k < T / 2; ++k) {
            const double pos = double (k) * A / T;
            const int b = int (pos); const float fr = float (pos - b);
            auto mag = [&a] (int j) { return std::hypot (a[size_t (2 * j)], a[size_t (2 * j + 1)]); };
            const float m = mag (b) * (1 - fr) + mag (b + 1) * fr;
            const float ph = rng.nextFloat() * juce::MathConstants<float>::twoPi;
            t[size_t (2 * k)] = m * std::cos (ph);
            t[size_t (2 * k + 1)] = m * std::sin (ph);
        }
        tf.performRealOnlyInverseTransform (t.data());
        s->tail.copyFrom (c, 0, t.data(), T);

        const float want = in.getRMSLevel (c, start, len), have = s->tail.getRMSLevel (c, 0, T);
        if (have > 0) s->tail.applyGain (c, 0, T, want / have);
    }
    if (chord) moving (in, end, s->tail);
    s->original = std::move (in);
    return s;
}

struct Sound : juce::SynthesiserSound {
    bool appliesToNote (int) override { return true; }
    bool appliesToChannel (int) override { return true; }
};

class Processor : public juce::AudioProcessor {
public:
    struct Voice : juce::SynthesiserVoice {
        Processor& p; double pos = 0, step = 1; float vel = 0; juce::ADSR env;
        explicit Voice (Processor& o) : p (o) {}
        bool canPlaySound (juce::SynthesiserSound*) override { return true; }
        void startNote (int note, float v, juce::SynthesiserSound*, int) override {
            if (! p.data) { clearCurrentNote(); return; }
            pos = 0; vel = v;
            step = p.data->tune * std::pow (2.0, (note - 60 + p.value ("tune")) / 12.0)
                   * p.data->rate / getSampleRate();
            env.setSampleRate (getSampleRate());
            env.setParameters ({ p.value ("attack"), p.value ("decay"), p.value ("sustain"), p.value ("release") });
            env.noteOn();
        }
        void stopNote (float, bool tail) override {
            if (tail) env.noteOff(); else { env.reset(); clearCurrentNote(); }
        }
        void pitchWheelMoved (int) override {}
        void controllerMoved (int, int) override {}
        static float read (const juce::AudioBuffer<float>& b, int c, double x) {
            const int i = int (x), j = (i + 1) % b.getNumSamples(); const float f = float (x - i);
            return b.getSample (c, i) * (1 - f) + b.getSample (c, j) * f;
        }
        void renderNextBlock (juce::AudioBuffer<float>& out, int from, int num) override {
            if (! isVoiceActive() || ! p.data) return;
            const auto& d = *p.data;
            for (int i = from; i < from + num; ++i) {
                const float g = env.getNextSample() * vel;
                const float x = juce::jlimit (0.0f, 1.0f, float ((pos - d.join) / d.fade));
                const float a = std::cos (x * juce::MathConstants<float>::halfPi);
                const float b = std::sin (x * juce::MathConstants<float>::halfPi);
                for (int c = 0; c < out.getNumChannels(); ++c) {
                    const int sc = juce::jmin (c, d.original.getNumChannels() - 1);
                    float y = 0;
                    if (pos < d.join + d.fade && pos < d.original.getNumSamples() - 1) y += a * read (d.original, sc, pos);
                    if (pos > d.join) y += b * read (d.tail, sc, std::fmod (pos - d.join, double (d.tail.getNumSamples())));
                    out.addSample (c, i, y * g);
                }
                pos += step;
                if (! env.isActive()) { clearCurrentNote(); break; }
            }
        }
    };

    juce::AudioProcessorValueTreeState params { *this, nullptr, "KJ", layout() };
    juce::Synthesiser synth;
    std::shared_ptr<SampleData> data;
    juce::SpinLock lock;

    Processor() : AudioProcessor (BusesProperties().withOutput ("Out", juce::AudioChannelSet::stereo(), true)) {
        synth.addSound (new Sound());
        for (int i = 0; i < 16; ++i) synth.addVoice (new Voice (*this));
    }
    static juce::AudioProcessorValueTreeState::ParameterLayout layout() {
        juce::AudioProcessorValueTreeState::ParameterLayout l;
        auto add = [&l] (const char* id, const char* name, float lo, float hi, float def, float skew) {
            l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { id, 1 }, name,
                   juce::NormalisableRange<float> (lo, hi, 0.001f, skew), def));
        };
        add ("attack", "Attack", 0.001f, 5.0f, 0.002f, 0.3f);
        add ("decay", "Decay", 0.001f, 5.0f, 0.5f, 0.3f);
        add ("sustain", "Sustain", 0.0f, 1.0f, 1.0f, 1.0f);
        add ("release", "Release", 0.005f, 10.0f, 0.4f, 0.3f);
        add ("tune", "Tune", -12.0f, 12.0f, 0.0f, 1.0f);
        add ("volume", "Volume", -48.0f, 6.0f, -6.0f, 1.0f);
        return l;
    }
    float value (const char* id) const { return params.getRawParameterValue (id)->load(); }

    juce::AudioBuffer<float> raw; double rawRate = 44100.0;
    float start = 0.0f, end = 1.0f; bool chord = false;

    void rebuild() {
        const int n = raw.getNumSamples();
        if (n < 4096) return;
        const int a = juce::jlimit (0, n - 4096, int (start * n));
        const int len = juce::jlimit (4096, n - a, int (end * n) - a);
        juce::AudioBuffer<float> part (raw.getNumChannels(), len);
        for (int c = 0; c < raw.getNumChannels(); ++c) part.copyFrom (c, 0, raw, c, a, len);
        if (a > 0) part.applyGainRamp (0, juce::jmin (len, int (rawRate * 0.002)), 0.0f, 1.0f);
        auto fresh = analyse (std::move (part), rawRate, chord);
        {
            const juce::SpinLock::ScopedLockType sl (lock);
            synth.allNotesOff (0, false);
            std::swap (data, fresh);
        }
        params.state.setProperty ("start", start, nullptr);
        params.state.setProperty ("end", end, nullptr);
        params.state.setProperty ("chord", chord, nullptr);
    }
    void set (const char* id, float v) {
        auto* q = params.getParameter (id);
        q->setValueNotifyingHost (q->convertTo0to1 (v));
    }
    bool load (const juce::File& file, bool fresh = true) {
        juce::AudioFormatManager fm; fm.registerBasicFormats();
        std::unique_ptr<juce::AudioFormatReader> r (fm.createReaderFor (file));
        if (r == nullptr || r->lengthInSamples < 4096) return false;
        const int n = int (juce::jmin (r->lengthInSamples, juce::int64 (r->sampleRate * 30)));
        raw.setSize (juce::jmin (2, int (r->numChannels)), n);
        r->read (&raw, 0, n, 0, true, true);
        rawRate = r->sampleRate;
        if (fresh) {                                   // fit the envelope to the new sample
            start = 0.0f; end = 1.0f;
            set ("attack", 0.002f); set ("decay", 0.5f); set ("sustain", 1.0f);
            set ("release", juce::jlimit (0.05f, 1.5f, float (n / rawRate) * 0.3f));
        }
        params.state.setProperty ("file", file.getFullPathName(), nullptr);
        rebuild();
        return true;
    }
    void prepareToPlay (double sr, int) override { synth.setCurrentPlaybackSampleRate (sr); }
    void releaseResources() override {}
    void processBlock (juce::AudioBuffer<float>& b, juce::MidiBuffer& m) override {
        juce::ScopedNoDenormals nd;
        b.clear();
        const juce::SpinLock::ScopedTryLockType sl (lock);
        if (! sl.isLocked()) return;
        synth.renderNextBlock (b, m, 0, b.getNumSamples());
        b.applyGain (juce::Decibels::decibelsToGain (value ("volume")));
    }
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "KJ-SYNTH"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 10.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock& mb) override {
        if (auto xml = params.copyState().createXml()) copyXmlToBinary (*xml, mb);
    }
    void setStateInformation (const void* d, int size) override {
        if (auto xml = getXmlFromBinary (d, size)) {
            params.replaceState (juce::ValueTree::fromXml (*xml));
            juce::File f (params.state.getProperty ("file").toString());
            start = params.state.getProperty ("start", 0.0f);
            end = params.state.getProperty ("end", 1.0f);
            chord = params.state.getProperty ("chord", false);
            if (f.existsAsFile()) load (f, false);
        }
    }
};

static const juce::Colour blue (0xff0071e3), navy (0xff06264d), ink (0xff1d1d1f), light (0xfff2f6fc), yellow (0xffffd60a);

struct Look : juce::LookAndFeel_V4 {
    void drawRotarySlider (juce::Graphics& g, int x, int y, int w, int h, float v,
                           float a0, float a1, juce::Slider&) override {
        auto c = juce::Rectangle<int> (x, y, w, h).toFloat().getCentre();
        const float r = juce::jmin (w, h) * 0.5f - 4.0f;
        auto arc = [&] (float to, juce::Colour col) {
            juce::Path p; p.addCentredArc (c.x, c.y, r, r, 0, a0, to, true);
            g.setColour (col);
            g.strokePath (p, juce::PathStrokeType (5.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        };
        arc (a1, juce::Colour (0xffd5e3f5)); arc (a0 + v * (a1 - a0), blue);
        g.setColour (juce::Colours::white);
        g.fillEllipse (c.x - r + 9, c.y - r + 9, (r - 9) * 2, (r - 9) * 2);
    }
};

class Editor : public juce::AudioProcessorEditor, public juce::FileDragAndDropTarget {
    Processor& p; Look look;
    juce::Slider knobs[6]; juce::Label names[6];
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> links[6];
    juce::TextButton loadButton { "Load sample" }, one { "One note" }, many { "Chord" };
    juce::TextEditor search;
    std::unique_ptr<juce::FileChooser> chooser;
    const juce::Rectangle<int> screen { 36, 90, 828, 268 }, wave { 60, 152, 780, 160 };
    int dragging = 0;
public:
    explicit Editor (Processor& o) : AudioProcessorEditor (o), p (o) {
        setLookAndFeel (&look);
        const char* ids[] = { "attack", "decay", "sustain", "release", "tune", "volume" };
        for (int i = 0; i < 6; ++i) {
            auto& k = knobs[i];
            k.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
            k.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 90, 18);
            k.setColour (juce::Slider::textBoxTextColourId, ink);
            k.setColour (juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
            addAndMakeVisible (k);
            auto* q = p.params.getParameter (ids[i]);
            links[i] = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (p.params, ids[i], k);
            k.setDoubleClickReturnValue (true, q->convertFrom0to1 (q->getDefaultValue()));
            names[i].setText (q->getName (16), juce::dontSendNotification);
            names[i].setJustificationType (juce::Justification::centred);
            names[i].setColour (juce::Label::textColourId, ink);
            addAndMakeVisible (names[i]);
        }
        loadButton.setColour (juce::TextButton::buttonColourId, juce::Colours::white);
        loadButton.setColour (juce::TextButton::textColourOffId, blue);
        loadButton.onClick = [this] {
            chooser = std::make_unique<juce::FileChooser> ("Choose a sample", juce::File(), "*.wav;*.aif;*.aiff;*.flac;*.mp3");
            chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                                  [this] (const juce::FileChooser& c) { p.load (c.getResult()); repaint(); });
        };
        for (auto* b : { &one, &many }) {
            b->setClickingTogglesState (true);
            b->setRadioGroupId (1);
            b->setColour (juce::TextButton::buttonColourId, juce::Colour (0xff1b4272));
            b->setColour (juce::TextButton::buttonOnColourId, juce::Colours::white);
            b->setColour (juce::TextButton::textColourOnId, navy);
        }
        (p.chord ? many : one).setToggleState (true, juce::dontSendNotification);
        one.onClick = [this] { mode (false); };
        many.onClick = [this] { mode (true); };
        search.setTextToShowWhenEmpty ("Search, then Enter", juce::Colours::grey);
        search.setColour (juce::TextEditor::backgroundColourId, juce::Colours::white);
        search.setColour (juce::TextEditor::textColourId, ink);
        search.onReturnKey = [this] { find(); };
        for (juce::Component* c : { (juce::Component*) &loadButton, (juce::Component*) &one,
                                    (juce::Component*) &many, (juce::Component*) &search })
            addAndMakeVisible (c);
        setSize (900, 540);
    }
    ~Editor() override { setLookAndFeel (nullptr); }
    void mode (bool chord) {
        if (p.chord != chord) { p.chord = chord; p.rebuild(); repaint(); }
    }
    void find() {   // searches the folder of the loaded sample
        const juce::File current (p.params.state.getProperty ("file").toString());
        juce::Array<juce::File> hits;
        for (auto& f : current.getParentDirectory().findChildFiles (juce::File::findFiles, false, "*.wav;*.aif;*.aiff;*.flac;*.mp3"))
            if (f.getFileName().containsIgnoreCase (search.getText()) && hits.size() < 30) hits.add (f);
        juce::PopupMenu m;
        for (int i = 0; i < hits.size(); ++i) m.addItem (i + 1, hits[i].getFileName());
        if (hits.isEmpty()) m.addItem (-1, "No matches. Load a sample from the folder to search.", false);
        juce::Component::SafePointer<Editor> safe (this);
        m.showMenuAsync (juce::PopupMenu::Options().withTargetComponent (search),
                         [safe, hits] (int r) { if (safe != nullptr && r > 0) { safe->p.load (hits[r - 1]); safe->repaint(); } });
    }
    void resized() override {
        loadButton.setBounds (36, 28, 130, 40);
        search.setBounds (684, 32, 180, 32);
        one.setBounds (360, 108, 90, 28); many.setBounds (450, 108, 90, 28);
        for (int i = 0; i < 6; ++i) {
            names[i].setBounds (60 + i * 130, 380, 130, 20);
            knobs[i].setBounds (60 + i * 130, 402, 130, 100);
        }
    }
    float markerX (float v) const { return wave.getX() + v * wave.getWidth() / 2; }
    void mouseDown (const juce::MouseEvent& e) override {
        dragging = 0;
        if (! p.data || ! wave.contains (e.getPosition())) return;
        const float a = std::abs (e.position.x - markerX (p.start)), b = std::abs (e.position.x - markerX (p.end));
        if (juce::jmin (a, b) < 14) dragging = a < b ? 1 : 2;
    }
    void mouseDrag (const juce::MouseEvent& e) override {
        if (dragging == 0) return;
        const float v = (e.position.x - wave.getX()) * 2 / wave.getWidth();
        if (dragging == 1) p.start = juce::jlimit (0.0f, p.end - 0.02f, v);
        else p.end = juce::jlimit (p.start + 0.02f, 1.0f, v);
        repaint();
    }
    void mouseUp (const juce::MouseEvent&) override {
        if (dragging != 0) { dragging = 0; p.rebuild(); repaint(); }
    }
    void paint (juce::Graphics& g) override {
        g.fillAll (light);
        g.setColour (ink);
        g.setFont (juce::Font (juce::FontOptions (24.0f, juce::Font::bold)));
        g.drawText ("KJ-SYNTH", 0, 28, getWidth(), 40, juce::Justification::centred);
        g.setColour (navy);
        g.fillRoundedRectangle (screen.toFloat(), 28.0f);
        g.setColour (juce::Colours::white);
        g.setFont (juce::Font (juce::FontOptions (14.0f)));
        if (! p.data) { g.drawText ("Drop a sample here", screen, juce::Justification::centred); return; }
        g.drawText (juce::File (p.params.state.getProperty ("file").toString()).getFileName(),
                    60, 108, 280, 28, juce::Justification::centredLeft);
        g.drawText ("Tuned to C", 690, 108, 150, 28, juce::Justification::centredRight);
        const int half = wave.getWidth() / 2;
        for (int x = 0; x < wave.getWidth(); x += 8) {
            const bool made = x >= half;
            const auto& src = made ? p.data->tail : p.raw;       // left: recording, right: continuation
            const int total = src.getNumSamples();
            const int at = int (juce::int64 (made ? x - half : x) * total / (made ? half * 2 : half));
            const float h = juce::jmin (1.0f, src.getMagnitude (0, at, juce::jmin (1024, total - at))) * 70.0f;
            g.setColour (made ? juce::Colour (0xff5ab4ff) : juce::Colours::white);
            g.fillRoundedRectangle (float (wave.getX() + x), wave.getCentreY() - h - 2, 4.0f, h * 2 + 4, 2.0f);
        }
        g.setColour (yellow);
        for (float v : { p.start, p.end }) g.fillRect (markerX (v) - 1.5f, float (wave.getY()), 3.0f, float (wave.getHeight()));
        g.setColour (juce::Colours::white);
        g.drawText ("Your sample", 60, 322, half, 20, juce::Justification::centred);
        g.drawText ("Continuation", 60 + half, 322, half, 20, juce::Justification::centred);
    }
    bool isInterestedInFileDrag (const juce::StringArray&) override { return true; }
    void filesDropped (const juce::StringArray& f, int, int) override { p.load (juce::File (f[0])); repaint(); }
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
