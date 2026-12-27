#include <juce_audio_utils/juce_audio_utils.h>
#include "BinaryData.h"
using namespace juce;

// все ручки 0..1; первые 46 участвуют в мутациях
static const char* ids[48] {"gPos","gSize","gDens","gSpray","gPitch","gLvl","wTab","wPos","wWarp","wDet","wSemi","wLvl",
 "nCol","nCrk","nDrone","nFb","nSweep","nLvl","fType","cut","res","drive","envAmt","formant","fA","fD","fS","fR","aA","aD","aS","aR",
 "l1Shape","l1Rate","l1Depth","l2Shape","l2Rate","l2Depth","shimmer","reverb","size","delay","dfb","smear","crush","width","vol","chaos"};
static const float defs[48] {.2f,.4f,.5f,.2f,.5f,.7f, 0,.3f,0,.2f,.5f,.5f, .5f,0,0,0,.2f,0, 0,.7f,.3f,.1f,.3f,0, .4f,.5f,.6f,.6f,.35f,.5f,.8f,.6f,
 0,.3f,.2f,0,.2f,.2f, .2f,.4f,.7f,.2f,.4f,.2f,0,.7f, .7f,.6f};
enum { gPos,gSize,gDens,gSpray,gPitch,gLvl,wTab,wPos,wWarp,wDet,wSemi,wLvl,nCol,nCrk,nDrone,nFb,nSweep,nLvl,fType,cut,res,drive,envAmt,formant,
       fA,fD,fS,fR,aA,aD,aS,aR,l1Shape,l1Rate,l1Depth,l2Shape,l2Rate,l2Depth,shimmer,reverb,size,delayMix,dfb,smear,crush,width,vol,chaos };
static const char* stepIds[16] {"st1","st2","st3","st4","st5","st6","st7","st8","st9","st10","st11","st12","st13","st14","st15","st16"};

static AudioProcessorValueTreeState::ParameterLayout layout()
{
    AudioProcessorValueTreeState::ParameterLayout l;
    for (int i = 0; i < 48; ++i) l.add(std::make_unique<AudioParameterFloat>(ParameterID{ids[i], 1}, ids[i], 0.0f, 1.0f, defs[i]));
    for (auto* id : {"sync", "hold", "drone", "every"}) l.add(std::make_unique<AudioParameterBool>(ParameterID{id, 1}, id, String(id) == "sync"));
    for (auto* id : stepIds) l.add(std::make_unique<AudioParameterBool>(ParameterID{id, 1}, id, true));
    l.add(std::make_unique<AudioParameterChoice>(ParameterID{"rate", 1}, "rate", StringArray{"1/4", "1/8", "1/16", "1/32"}, 2));
    return l;
}

struct Svf
{
    float a = 0, b = 0;
    void run(float x, float g, float k, float& lo, float& band, float& hi)
    {
        band = (a + g * (x - b)) / (1 + g * (g + k)); lo = b + g * band;
        a = 2 * band - a; b = 2 * lo - b; hi = x - k * band - lo;
    }
};
struct Grain { float pos = 0, inc = 1, t = 1, step = 1, pan = 0.5f; };
struct Voice
{
    int note = 48, spawn = 0, wr = 0;
    bool key = false, on = false;
    uint32 age = 0;
    Grain grains[24];
    float ph1 = 0, ph2 = 0, sub1 = 0, sub2 = 0, nlp = 0, comb[4096] {}, g = 0.1f, fg = 0.1f;
    Svf flt[2], form[2];
    ADSR amp, filt;
};

struct Synth : AudioProcessor, AsyncUpdater
{
    AudioProcessorValueTreeState state { *this, nullptr, "STATE", layout() };
    MidiKeyboardState keys;
    Voice voices[6];
    Random rnd;
    AudioBuffer<float> sample;
    double sampleRate = 44100;
    SpinLock sampleLock;
    float table[4][8][2049] {};
    float sr = 44100, lfo1 = 0, lfo2 = 0, held1 = 0, gate = 1, crushHold[2] {}, ap[2][4][1600] {}, shimBuf[8192] {}, shimPh = 0, shimOut = 0;
    AudioBuffer<float> delayBuf;
    Reverb verb;
    double ph1 = 0, ph2 = 0, ppq = 0;
    int tick = 0, step = -1, apPos = 0, dPos = 0, sPos = 0, crushCount = 0, physical = 0;
    uint32 clock = 0;
    std::vector<std::vector<float>> history;
    std::atomic<float> uiBend { 0 }, uiWheel { 0 }, level { 0 }, bpmShown { 120 };
    std::atomic<int> stepShown { -1 }, mutations { 0 };

    Synth() : AudioProcessor(BusesProperties().withOutput("Out", AudioChannelSet::stereo(), true))
    {
        for (int t = 0; t < 4; ++t)
            for (int f = 0; f < 8; ++f)
                for (int i = 0; i <= 2048; ++i)
                {
                    float v = 0, x = MathConstants<float>::twoPi * i / 2048.0f;
                    for (int h = 1; h <= 32; ++h)
                    {
                        float amp = t == 0 ? (h <= 1 + f * 4 ? 1.0f / h : 0)
                                  : t == 1 ? std::exp(-std::abs(h - 1.0f - f * 3) * 0.6f)
                                  : t == 2 ? (h % 2 ? 1.0f / h : f / (8.0f * h))
                                  : (((h * h + f * 7) % 11) < 3 ? 1.5f / h : 0);
                        v += amp * std::sin(h * x);
                    }
                    table[t][f][i] = v * 0.5f;
                }
        builtIn();
    }
    ~Synth() override { cancelPendingUpdate(); }

    void builtIn()
    {
        AudioBuffer<float> b(1, 44100 * 4);
        Random r(7); float lp = 0;
        for (int i = 0; i < b.getNumSamples(); ++i)
        {
            float t = i / 44100.0f, v = 0;
            for (int h = 1; h < 9; ++h) v += std::sin(MathConstants<float>::twoPi * 130.81f * h * t * (1 + 0.002f * h)) * (0.5f + 0.5f * std::sin(t * h * 1.3f)) / h;
            lp += 0.05f * (r.nextFloat() * 2 - 1 - lp);
            b.setSample(0, i, v * 0.3f + lp * std::sin(t * 2.1f));
        }
        const SpinLock::ScopedLockType sl(sampleLock);
        sample = std::move(b); sampleRate = 44100;
    }
    bool loadSample(const File& file)
    {
        AudioFormatManager fm; fm.registerBasicFormats();
        std::unique_ptr<AudioFormatReader> r(fm.createReaderFor(file));
        if (r == nullptr || r->lengthInSamples < 64) return false;
        const int len = (int) jmin(r->lengthInSamples, (int64) (r->sampleRate * 60));
        AudioBuffer<float> b(1, len);
        r->read(&b, 0, len, 0, true, false);
        {
            const SpinLock::ScopedLockType sl(sampleLock);
            sample = std::move(b); sampleRate = r->sampleRate;
        }
        state.state.setProperty("sample", file.getFullPathName(), nullptr);
        return true;
    }

    float get(const char* id) const { return state.getRawParameterValue(id)->load(); }
    void set(const char* id, float norm) { state.getParameter(id)->setValueNotifyingHost(norm); }

    // мутации вызываются только из потока интерфейса
    void remember()
    {
        std::vector<float> v;
        for (int i = 0; i < 46; ++i) v.push_back(get(ids[i]));
        history.push_back(v);
        if (history.size() > 20) history.erase(history.begin());
    }
    void randomise(Random& r, float amount)
    {
        for (int i = 0; i < 46; ++i)
        {
            float t = r.nextFloat();
            if (i == crush || i == nCrk || i == aA || i == fA) t = t * t * t;
            if (i == res || i == dfb || i == nFb) t *= 0.8f;
            if (i == gLvl || i == wLvl) t = 0.3f + 0.6f * t;
            if (i == aS) t = 0.4f + 0.6f * t;
            if (i == cut) t = 0.25f + 0.75f * t;
            const float old = get(ids[i]);
            set(ids[i], old + (t - old) * amount);
        }
        ++mutations;
    }
    void mutate() { remember(); randomise(rnd, jmax(0.05f, get("chaos"))); }
    void back()
    {
        if (history.empty()) return;
        for (int i = 0; i < 46; ++i) set(ids[i], history.back()[(size_t) i]);
        history.pop_back(); ++mutations;
    }
    void handleAsyncUpdate() override { mutate(); }

    void start(int note)
    {
        Voice* v = nullptr;
        for (auto& x : voices) if (x.on && x.note == note) v = &x;
        if (v == nullptr) for (auto& x : voices) if (! x.amp.isActive()) { v = &x; break; }
        if (v == nullptr) { v = voices; for (auto& x : voices) if (x.age < v->age) v = &x; }
        v->note = note; v->on = v->key = true; v->age = ++clock; v->spawn = 0;
        v->amp.noteOn(); v->filt.noteOn(); tick = 0;
    }
    void release(Voice& v) { v.on = false; v.amp.noteOff(); v.filt.noteOff(); }
    void handle(const MidiMessage& m)
    {
        if (m.isNoteOn())
        {
            if (get("hold") > 0.5f && physical == 0) for (auto& v : voices) if (v.on) release(v);
            if (get("drone") > 0.5f) for (auto& v : voices) if (v.on && ! v.key) release(v);
            ++physical;
            if (get("every") > 0.5f) triggerAsyncUpdate();
            start(m.getNoteNumber());
        }
        else if (m.isNoteOff())
        {
            physical = jmax(0, physical - 1);
            for (auto& v : voices)
                if (v.note == m.getNoteNumber() && v.key)
                {
                    v.key = false;
                    if (get("hold") < 0.5f && get("drone") < 0.5f) release(v);
                }
        }
        else if (m.isPitchWheel()) uiBend = (m.getPitchWheelValue() - 8192) / 8192.0f;
        else if (m.isController() && m.getControllerNumber() == 1) uiWheel = m.getControllerValue() / 127.0f;
        else if (m.isAllNotesOff() || m.isAllSoundOff()) { for (auto& v : voices) release(v); physical = 0; }
    }

    void prepareToPlay(double rate, int) override
    {
        sr = (float) rate;
        for (auto& v : voices) { v.amp.setSampleRate(rate); v.filt.setSampleRate(rate); v.amp.reset(); v.filt.reset(); v.on = v.key = false; }
        delayBuf.setSize(2, (int) rate * 4); delayBuf.clear();
        verb.setSampleRate(rate); verb.reset(); keys.reset(); physical = 0;
    }
    void releaseResources() override {}

    static float shape(float s, double p, float held)
    {
        const float f = (float) p;
        return s < 0.33f ? std::sin(MathConstants<float>::twoPi * f) : s < 0.66f ? 4 * std::abs(f - 0.5f) - 1 : held;
    }

    using AudioProcessor::processBlock;
    void processBlock(AudioBuffer<float>& buf, MidiBuffer& midi) override
    {
        ScopedNoDenormals nd;
        const int n = buf.getNumSamples();
        keys.processNextMidiBuffer(midi, 0, n, true);
        buf.clear();
        if (buf.getNumChannels() < 2 || delayBuf.getNumSamples() == 0) return;
        float p[48]; for (int i = 0; i < 48; ++i) p[i] = get(ids[i]);
        const bool sync = get("sync") > 0.5f, drone = get("drone") > 0.5f, hold = get("hold") > 0.5f;

        double bpm = 120; bool playing = false;
        if (sync) if (auto* head = getPlayHead()) if (auto pos = head->getPosition())
        {
            if (auto b = pos->getBpm()) bpm = *b;
            if (auto q = pos->getPpqPosition()) if (pos->getIsPlaying()) { ppq = *q; playing = true; }
        }
        bpmShown = (float) bpm;
        const double beat = bpm / 60.0 / sr;

        bool any = false;
        for (auto& v : voices)
        {
            if (v.on && ! v.key && ! hold && ! drone) release(v);
            any = any || v.on;
        }
        if (drone && ! any) { start(48); voices[0].key = false; for (auto& v : voices) if (v.on) v.key = false; }

        auto time = [](float x) { return 0.002f * std::pow(4000.0f, x); };
        for (auto& v : voices)
        {
            v.amp.setParameters({time(p[aA]), time(p[aD]), p[aS], time(p[aR])});
            v.filt.setParameters({time(p[fA]), time(p[fD]), p[fS], time(p[fR])});
        }
        Reverb::Parameters rp; rp.roomSize = p[size]; rp.damping = 0.35f; rp.wetLevel = 0.4f; rp.dryLevel = 0; rp.width = 1;
        verb.setParameters(rp);

        const double perBeat[] { 1, 2, 4, 8 };
        const int div = (int) get("rate");
        bool steps[16]; for (int i = 0; i < 16; ++i) steps[i] = get(stepIds[i]) > 0.5f;
        const int delayLen = jlimit(1, delayBuf.getNumSamples() - 1, (int) (0.75 / beat));
        // темп LFO: в долях такта при синхронизации, иначе в герцах
        auto lfoInc = [&](float x) { return sync ? beat / std::pow(2.0, 5 - (int) (x * 7.99f)) : 0.03 * std::pow(600.0, (double) x) / sr; };
        const double inc1 = lfoInc(p[l1Rate]), inc2 = lfoInc(p[l2Rate]);

        const SpinLock::ScopedTryLockType sl(sampleLock);
        const int len = sl.isLocked() ? sample.getNumSamples() : 0;
        const float* src = len > 0 ? sample.getReadPointer(0) : nullptr;
        const int grainLen = (int) ((0.01f + p[gSize] * p[gSize] * 0.6f) * sr);
        const int every = jmax(16, (int) (sr / (2.0f + p[gDens] * p[gDens] * 80.0f)));
        const float overlap = 1.0f / std::sqrt(jmax(1.0f, grainLen / (float) every));
        const int tab = jmin(3, (int) (p[wTab] * 4));
        float peak = 0;

        auto it = midi.begin();
        for (int i = 0; i < n; ++i)
        {
            while (it != midi.end() && (*it).samplePosition <= i) { handle((*it).getMessage()); ++it; }

            ppq += beat;
            const int s16 = (int) std::floor(ppq * perBeat[div]);
            step = ((s16 % 16) + 16) % 16;
            gate += ((steps[step] ? 1.0f : 0.0f) - gate) * 0.004f;

            const double before = ph1;
            if (sync && playing) { ph1 = ppq * inc1 / beat; ph2 = ppq * inc2 / beat; }
            else { ph1 += inc1; ph2 += inc2; }
            ph1 -= std::floor(ph1); ph2 -= std::floor(ph2);
            if (ph1 < before) held1 = rnd.nextFloat() * 2 - 1;
            const bool control = tick-- <= 0;
            if (control)
            {
                tick = 31;
                lfo1 = shape(p[l1Shape], ph1, held1) * jmin(1.0f, p[l1Depth] + uiWheel.load());
                lfo2 = shape(p[l2Shape], ph2, held1) * p[l2Depth];
            }

            float L = 0, R = 0;
            for (auto& v : voices)
            {
                if (! v.amp.isActive()) continue;
                const float note = v.note + uiBend.load() * 2;
                const float fe = v.filt.getNextSample();
                if (control)
                {
                    const float fc = 30.0f * std::pow(500.0f, p[cut]) * std::pow(2.0f, fe * p[envAmt] * 5 + lfo1 * 2);
                    v.g = std::tan(MathConstants<float>::pi * jlimit(20.0f, sr * 0.45f, fc) / sr);
                    v.fg = std::tan(MathConstants<float>::pi * jmin(sr * 0.45f, 300.0f * std::pow(9.0f, p[formant])) / sr);
                }
                const float hz = 440.0f * std::pow(2.0f, (note - 69) / 12.0f);
                float x[2] {};

                if (src != nullptr)
                {
                    if (--v.spawn <= 0)
                    {
                        v.spawn = every;
                        for (auto& gr : v.grains) if (gr.t >= 1)
                        {
                            float at = p[gPos] + lfo2 * 0.3f + (rnd.nextFloat() - 0.5f) * p[gSpray];
                            at -= std::floor(at);
                            gr.pos = at * (len - 1); gr.t = 0; gr.step = 1.0f / grainLen;
                            gr.inc = (float) (sampleRate / sr) * std::pow(2.0f, (note - 60 + std::round((p[gPitch] - 0.5f) * 48)) / 12.0f);
                            gr.pan = 0.5f + (rnd.nextFloat() - 0.5f) * p[width];
                            break;
                        }
                    }
                    for (auto& gr : v.grains) if (gr.t < 1)
                    {
                        const int a = (int) gr.pos % len;
                        const float fr = gr.pos - std::floor(gr.pos);
                        const float w = std::sin(MathConstants<float>::pi * gr.t);
                        const float s = (src[a] + (src[(a + 1) % len] - src[a]) * fr) * w * w * p[gLvl] * overlap;
                        x[0] += s * (1 - gr.pan); x[1] += s * gr.pan;
                        gr.pos += gr.inc; gr.t += gr.step;
                    }
                }

                const float frame = jlimit(0.0f, 6.99f, (p[wPos] + lfo1 * 0.4f) * 7);
                const int f0 = (int) frame;
                const float ft = frame - f0, semi = std::round((p[wSemi] - 0.5f) * 24);
                const float winc = hz * std::pow(2.0f, semi / 12.0f) / sr;
                auto read = [&](float phase) {
                    const float warped = std::pow(phase, 1.0f + p[wWarp] * 3);
                    const int k = jlimit(0, 2047, (int) (warped * 2048));
                    return table[tab][f0][k] * (1 - ft) + table[tab][f0 + 1][k] * ft;
                };
                v.ph1 += winc * (1 + p[wDet] * 0.01f); v.ph1 -= std::floor(v.ph1);
                v.ph2 += winc * (1 - p[wDet] * 0.01f); v.ph2 -= std::floor(v.ph2);
                x[0] += read(v.ph1) * p[wLvl] * 0.6f; x[1] += read(v.ph2) * p[wLvl] * 0.6f;

                const float white = rnd.nextFloat() * 2 - 1;
                v.nlp += (0.01f + p[nCol] * p[nCol] * 0.99f) * (white - v.nlp);
                const float sweep = 1.0f - p[nSweep] * (0.5f + 0.5f * lfo2);
                float noisy = v.nlp * p[nLvl] * sweep;
                if (rnd.nextFloat() < p[nCrk] * 0.002f) noisy += white * 3;
                v.sub1 += hz * 0.5f / sr; v.sub1 -= std::floor(v.sub1);
                v.sub2 += hz * 0.503f / sr; v.sub2 -= std::floor(v.sub2);
                noisy += (std::sin(MathConstants<float>::twoPi * v.sub1) + std::sin(MathConstants<float>::twoPi * v.sub2)) * p[nDrone] * 0.3f;
                const int back = jlimit(1, 4095, (int) (sr / hz));
                noisy += v.comb[(v.wr - back) & 4095] * p[nFb] * 0.95f;
                v.comb[v.wr] = std::tanh(noisy); v.wr = (v.wr + 1) & 4095;

                const float a = v.amp.getNextSample();
                for (int c = 0; c < 2; ++c)
                {
                    float lo, band, hi, l2, b2, h2;
                    v.flt[c].run(std::tanh((x[c] + noisy) * (1 + p[drive] * 5)), v.g, 2.0f - p[res] * 1.9f, lo, band, hi);
                    const float t = p[fType] * 2;
                    float y = t < 1 ? lo + (band - lo) * t : band + (hi - band) * (t - 1);
                    v.form[c].run(y, v.fg, 0.15f, l2, b2, h2);
                    y += (b2 * 0.4f - y) * p[formant];
                    (c == 0 ? L : R) += y * a * 0.3f;
                }
            }
            L *= gate; R *= gate;

            float s[2] { L, R };
            if (p[crush] > 0.01f)
            {
                if (--crushCount <= 0)
                {
                    crushCount = 1 + (int) (p[crush] * 24);
                    const float q = std::pow(2.0f, 12 - p[crush] * 9);
                    for (int c = 0; c < 2; ++c) crushHold[c] = std::round(s[c] * q) / q;
                }
                s[0] = crushHold[0]; s[1] = crushHold[1];
            }
            const int sizes[4] { 223, 557, 997, 1499 };
            for (int c = 0; c < 2; ++c)
                for (int k = 0; k < 4; ++k)
                {
                    float& d = ap[c][k][apPos % (sizes[k] + c * 23)];
                    const float g = p[smear] * 0.7f, out = d - g * s[c];
                    d = s[c] + g * out; s[c] = out;
                }
            ++apPos;
            for (int c = 0; c < 2; ++c)
            {
                const float echo = delayBuf.getSample(c, (dPos - delayLen + delayBuf.getNumSamples()) % delayBuf.getNumSamples());
                delayBuf.setSample(c, dPos, s[c] * p[delayMix] + delayBuf.getSample(1 - c, (dPos - delayLen + delayBuf.getNumSamples()) % delayBuf.getNumSamples()) * p[dfb] * 0.9f);
                s[c] += echo;
            }
            dPos = (dPos + 1) % delayBuf.getNumSamples();

            float wl = (s[0] + shimOut * p[shimmer] * 0.5f) * p[reverb], wr = (s[1] + shimOut * p[shimmer] * 0.5f) * p[reverb];
            verb.processStereo(&wl, &wr, 1);
            shimBuf[sPos] = 0.5f * (wl + wr);
            shimPh += 1.0f / 4096; shimPh -= std::floor(shimPh);
            shimOut = 0;
            for (float o : { 0.0f, 0.5f })
            {
                const float q = std::fmod(shimPh + o, 1.0f);
                shimOut += shimBuf[(sPos - (int) ((1 - q) * 4096) + 8192) & 8191] * std::sin(MathConstants<float>::pi * q);
            }
            sPos = (sPos + 1) & 8191;

            const float mid = (s[0] + s[1]) * 0.5f, side = (s[0] - s[1]) * p[width];
            const float outL = std::tanh((mid + side + wl) * p[vol] * 1.2f), outR = std::tanh((mid - side + wr) * p[vol] * 1.2f);
            buf.setSample(0, i, outL); buf.setSample(1, i, outR);
            peak = jmax(peak, std::abs(outL), std::abs(outR));
        }
        level = peak; stepShown = step;
    }

    const String getName() const override { return "MY NOIZ"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 10.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const String getProgramName(int) override { return {}; }
    void changeProgramName(int, const String&) override {}
    bool hasEditor() const override { return true; }
    AudioProcessorEditor* createEditor() override;
    void restore(const XmlElement& xml)
    {
        state.replaceState(ValueTree::fromXml(xml));
        const File f(state.state.getProperty("sample").toString());
        if (! f.existsAsFile() || ! loadSample(f)) builtIn();
    }
    void getStateInformation(MemoryBlock& d) override
    {
        if (auto xml = state.copyState().createXml()) copyXmlToBinary(*xml, d);
    }
    void setStateInformation(const void* d, int n) override
    {
        if (auto xml = getXmlFromBinary(d, n)) restore(*xml);
    }
};

static const StringArray factoryNames {"Black Hole","Cold Nebula","Iron Rain","Ghost Choir","Deep Signal","Rust Engine","Event Horizon","Glass Swarm",
    "Void Sweep","Abyss Drone","Static Bloom","Alien Tide","Broken Radio","Solar Wind","Crypt Air","Pulse Creature"};
static File userDir()
{
    auto d = File::getSpecialLocation(File::userApplicationDataDirectory).getChildFile("MY NOIZ");
    d.createDirectory(); return d;
}
const Colour red(0xffc8202c), bone(0xffb9d8c6), dark(0xff1b1628);

struct Look : LookAndFeel_V4
{
    Image img = ImageCache::getFromMemory(BinaryData::knob_png, BinaryData::knob_pngSize);
    void drawRotarySlider(Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, Slider&) override
    {
        Rectangle<float> r((float) x, (float) y, (float) w, (float) h);
        g.drawImage(img, r);
        const float a = a0 + (a1 - a0) * pos;
        g.setColour(red);
        g.drawLine({r.getCentre().getPointOnCircumference(w * 0.15f, a), r.getCentre().getPointOnCircumference(w * 0.47f, a)}, 4.0f);
    }
    void drawButtonBackground(Graphics& g, Button& b, const Colour&, bool, bool down) override
    {
        const bool on = b.getToggleState();
        const Colour c = b.findColour(TextButton::buttonOnColourId);
        auto r = b.getLocalBounds().toFloat().reduced(1);
        g.setColour(on ? c : dark.brighter(down ? 0.2f : 0.0f)); g.fillRoundedRectangle(r, 8);
        g.setColour(c); g.drawRoundedRectangle(r, 8, 1.5f);
    }
    void drawButtonText(Graphics& g, TextButton& b, bool, bool) override
    {
        g.setColour(b.getToggleState() ? Colour(0xff07040c) : b.findColour(TextButton::buttonOnColourId));
        g.setFont(FontOptions(16.0f, Font::bold));
        g.drawText(b.getButtonText(), b.getLocalBounds(), Justification::centred);
    }
};

struct Keys : MidiKeyboardComponent
{
    using MidiKeyboardComponent::MidiKeyboardComponent;
    void drawWhiteNote(int, Graphics& g, Rectangle<float> a, bool down, bool, Colour, Colour) override
    {
        g.setColour(down ? Colour(0xff6a101a) : Colour(0xff141217)); g.fillRoundedRectangle(a.reduced(1, 0), 4);
        g.setColour(Colour(0xff3a333f)); g.drawRoundedRectangle(a.reduced(1, 0), 4, 1);
    }
    void drawBlackNote(int, Graphics& g, Rectangle<float> a, bool down, bool, Colour) override
    {
        g.setColour(down ? red : Colour(0xff06040a)); g.fillRoundedRectangle(a, 4);
        g.setColour(Colour(0xff4a1218)); g.drawRoundedRectangle(a, 4, 1.2f);
    }
};

// живой глаз: зрачок реагирует на громкость, при мутации моргает
struct Eye : Component
{
    float open = 1, wide = 9, look = 0;
    int blink = 0;
    std::function<void()> click;
    void mouseDown(const MouseEvent&) override { click(); }
    void paint(Graphics& g) override
    {
        const float cx = 130, cy = 80, ew = 118, eh = 66 * open;
        Path p;
        p.startNewSubPath(cx - ew, cy);
        p.cubicTo(cx - 60, cy - eh * 1.35f, cx + 60, cy - eh * 1.35f, cx + ew, cy);
        p.cubicTo(cx + 60, cy + eh * 1.1f, cx - 60, cy + eh * 1.1f, cx - ew, cy);
        p.closeSubPath();
        DropShadow(Colour(0xffa0000f), 16, {}).drawForPath(g, p);
        {
            Graphics::ScopedSaveState save(g);
            g.reduceClipRegion(p);
            g.setGradientFill({Colour(0xff9a706a), cx, cy, Colour(0xff160606), cx + ew, cy, true}); g.fillAll();
            const float ix = cx + look;
            g.setGradientFill({Colour(0xffffb018), ix, cy, Colour(0xff5a0808), ix + 54, cy, true});
            g.fillEllipse(ix - 54, cy - 54, 108, 108);
            g.setColour(Colour(0x55200000));
            for (int i = 0; i < 60; ++i) g.drawLine({Point<float>(ix, cy).getPointOnCircumference(16, i * 0.105f), Point<float>(ix, cy).getPointOnCircumference(52, i * 0.105f + 0.06f)}, 2);
            g.setColour(Colours::black); g.fillEllipse(ix - wide, cy - 46, wide * 2, 92);
            g.setColour(Colour(0xfffff4e8)); g.fillEllipse(ix + 14, cy - 30, 18, 16);
        }
        g.setColour(Colour(0xff46141e)); g.strokePath(p, PathStrokeType(7));
    }
};

struct Panel : Component
{
    Synth& s;
    Image bg = ImageCache::getFromMemory(BinaryData::bg_jpg, BinaryData::bg_jpgSize);
    String name = "Init";
    std::vector<float> scope = std::vector<float>(120, 0.0f);
    Panel(Synth& p) : s(p) {}
    void paint(Graphics& g) override
    {
        g.drawImageAt(bg, 0, 0);
        g.setColour(bone); g.setFont(FontOptions(30.0f, Font::bold));
        g.drawText(name, 686, 70, 400, 50, Justification::centredLeft);
        g.setFont(FontOptions(44.0f, Font::bold));
        g.drawText(String(s.bpmShown.load(), 1), 1520, 84, 190, 56, Justification::centred);

        // гранулы: волна сэмпла и облако вокруг позиции
        const int len = s.sample.getNumSamples();
        g.setColour(Colour(0xff4f7f6a));
        for (int x = 0; len > 0 && x < 480; x += 3)
        {
            const float v = jmin(1.0f, std::abs(s.sample.getSample(0, (int) ((int64) x * (len - 1) / 480)))) * 40;
            g.drawVerticalLine(115 + x, 280 - v, 280 + v + 1);
        }
        Random r(Time::getMillisecondCounter() / 80);
        g.setColour(bone);
        for (int i = 0; i < 60; ++i)
        {
            const float x = 115 + 480 * jlimit(0.0f, 1.0f, s.get("gPos") + (r.nextFloat() - 0.5f) * s.get("gSpray"));
            g.fillEllipse(x, 245 + r.nextFloat() * 70, 4, 4);
        }
        const int tab = jmin(3, (int) (s.get("wTab") * 4)), pos = (int) (s.get("wPos") * 7);
        for (int f = 7; f >= 0; --f)
        {
            Path p;
            for (int i = 0; i <= 100; ++i)
            {
                const float x = 675 + i * 3.6f + f * 12, y = 312 - f * 8 - s.table[tab][f][i * 2048 / 100] * 18;
                if (i == 0) p.startNewSubPath(x, y); else p.lineTo(x, y);
            }
            g.setColour(f == pos ? red : Colour(0xff5f8c9b).withAlpha(0.6f));
            g.strokePath(p, PathStrokeType(f == pos ? 2.5f : 1.2f));
        }
        g.setColour(red);
        for (int i = 0; i < 120; ++i) g.fillRect(1205.0f + i * 4, 280 - scope[(size_t) i] * 40, 3.0f, scope[(size_t) i] * 80 + 1);
    }
};

struct Editor : AudioProcessorEditor, Timer, FileDragAndDropTarget
{
    Synth& s;
    Look look;
    Panel panel;
    Eye eye;
    Keys kb;
    Slider pitchW, modW;
    TextEditor nameBox;
    std::unique_ptr<FileChooser> chooser;
    OwnedArray<Slider> knobs;
    OwnedArray<AudioProcessorValueTreeState::SliderAttachment> knobLinks;
    OwnedArray<TextButton> btns;
    OwnedArray<AudioProcessorValueTreeState::ButtonAttachment> btnLinks;
    TextButton* stepBtn[16]; TextButton* rateBtn;
    int seen = 0;

    TextButton* button(const String& text, Rectangle<int> r, Colour c, const String& id = {})
    {
        auto* b = btns.add(new TextButton(text));
        b->setBounds(r); b->setColour(TextButton::buttonOnColourId, c);
        panel.addAndMakeVisible(b);
        if (id.isNotEmpty()) { b->setClickingTogglesState(true); btnLinks.add(new AudioProcessorValueTreeState::ButtonAttachment(s.state, id, *b)); }
        return b;
    }

    Editor(Synth& p) : AudioProcessorEditor(p), s(p), panel(p), kb(p.keys, MidiKeyboardComponent::horizontalKeyboard)
    {
        setLookAndFeel(&look);
        addAndMakeVisible(panel); panel.setBounds(0, 0, 1800, 1120);
        for (int i = 0; i < 48; ++i)
        {
            int x, y = 366, r = 28;
            if (i < 18)      x = 140 + (i / 6) * 545 + (i % 6) * 86;
            else if (i < 24) { x = 146 + (i - 18) * 116; y = 518; r = 30; }
            else if (i < 32) { x = (i < 28 ? 833 + (i - 24) * 93 : 1211 + (i - 28) * 93); y = 518; r = 30; }
            else if (i < 38) { x = 146 + (i - 32) * 116; y = 662; r = 22; }
            else if (i < 46) { x = 850 + (i - 38) * 114; y = 662; r = 22; }
            else if (i == vol) { x = 1627; y = 518; r = 30; }
            else             { x = 1436; y = 150; r = 17; }
            auto* sl = knobs.add(new Slider(Slider::RotaryHorizontalVerticalDrag, Slider::NoTextBox));
            sl->setBounds(x - r, y - r, 2 * r, 2 * r);
            panel.addAndMakeVisible(sl);
            knobLinks.add(new AudioProcessorValueTreeState::SliderAttachment(s.state, ids[i], *sl));
        }
        const Colour green(0xff96bea0), teal(0xff5f8c9b);
        button("SYNC DAW", {110, 753, 120, 40}, green, "sync");
        button("HOLD", {242, 753, 90, 40}, green, "hold");
        button("DRONE", {344, 753, 100, 40}, red, "drone");
        rateBtn = button("RATE", {470, 753, 130, 40}, green);
        rateBtn->onClick = [this] { auto* q = s.state.getParameter("rate"); q->setValueNotifyingHost(q->convertTo0to1((float) (((int) s.get("rate") + 1) % 4))); };
        for (int i = 0; i < 16; ++i) stepBtn[i] = button(String(i + 1), {650 + i * 64 + (i / 4) * 6, 755, 52, 36}, red, stepIds[i]);
        button("PATCHES", {668, 146, 136, 32}, teal)->onClick = [this] { menu(); };
        button("SAVE", {815, 146, 136, 32}, teal)->onClick = [this] {
            const File f = userDir().getChildFile(panel.name + ".mmpreset");
            if (f.existsAsFile()) save(panel.name); else askName(); };
        button("SAVE AS", {962, 146, 136, 32}, teal)->onClick = [this] { askName(); };
        button("BACK", {1362, 46, 148, 36}, teal)->onClick = [this] { s.back(); };
        button("EVERY KEY", {1362, 90, 148, 36}, red, "every");
        button("LOAD SAMPLE", {464, 238, 134, 26}, green)->onClick = [this] {
            chooser = std::make_unique<FileChooser>("Sample", File(), "*.wav;*.aif;*.aiff;*.flac;*.ogg;*.mp3");
            chooser->launchAsync(FileBrowserComponent::openMode | FileBrowserComponent::canSelectFiles,
                                 [this](const FileChooser& c) { if (c.getResult().existsAsFile()) s.loadSample(c.getResult()); }); };

        panel.addAndMakeVisible(eye); eye.setBounds(1098, 24, 260, 160);
        eye.click = [this] { s.mutate(); };

        for (auto* w : { &pitchW, &modW })
        {
            w->setSliderStyle(Slider::LinearVertical); w->setTextBoxStyle(Slider::NoTextBox, false, 0, 0);
            w->setColour(Slider::thumbColourId, bone); w->setColour(Slider::trackColourId, Colour(0xff3a2060));
            w->setColour(Slider::backgroundColourId, Colour(0xff05030a));
            panel.addAndMakeVisible(w);
        }
        pitchW.setRange(-1, 1); modW.setRange(0, 1);
        pitchW.setBounds(122, 846, 68, 200); modW.setBounds(224, 846, 68, 200);
        pitchW.onValueChange = [this] { s.uiBend = (float) pitchW.getValue(); };
        pitchW.onDragEnd = [this] { pitchW.setValue(0); };
        modW.onValueChange = [this] { s.uiWheel = (float) modW.getValue(); };

        kb.setAvailableRange(36, 96); kb.setKeyWidth(1378.0f / 36.0f); kb.setScrollButtonsVisible(false);
        kb.setBounds(336, 836, 1378, 250); panel.addAndMakeVisible(kb);

        panel.addChildComponent(nameBox);
        nameBox.setBounds(680, 72, 405, 44); nameBox.setFont(FontOptions(24.0f));
        nameBox.onReturnKey = [this] { save(File::createLegalFileName(nameBox.getText().trim())); nameBox.setVisible(false); };
        nameBox.onEscapeKey = [this] { nameBox.setVisible(false); };

        panel.name = s.state.state.getProperty("preset", "Init").toString();
        setResizable(true, true); setResizeLimits(900, 560, 1800, 1120);
        getConstrainer()->setFixedAspectRatio(1800.0 / 1120.0);
        setSize(1080, 672);
        startTimerHz(30);
    }
    ~Editor() override { setLookAndFeel(nullptr); }
    void resized() override { panel.setTransform(AffineTransform::scale(getWidth() / 1800.0f)); }

    bool isInterestedInFileDrag(const StringArray&) override { return true; }
    void filesDropped(const StringArray& files, int, int) override { s.loadSample(File(files[0])); }

    void setName_(const String& n) { panel.name = n; s.state.state.setProperty("preset", n, nullptr); }
    void menu()
    {
        PopupMenu m, user;
        for (int i = 0; i < 16; ++i) m.addItem(i + 1, factoryNames[i]);
        auto files = userDir().findChildFiles(File::findFiles, false, "*.mmpreset");
        files.sort();
        for (int i = 0; i < files.size(); ++i) user.addItem(100 + i, files[i].getFileNameWithoutExtension());
        m.addSubMenu("USER", user);
        m.showMenuAsync(PopupMenu::Options().withTargetScreenArea(panel.localAreaToGlobal(Rectangle<int>(668, 146, 136, 32))),
            [this, files](int r) {
                if (r <= 0) return;
                s.remember();
                if (r >= 100)
                {
                    if (auto xml = parseXML(files[r - 100])) s.restore(*xml);
                    setName_(files[r - 100].getFileNameWithoutExtension());
                }
                else
                {
                    Random seeded(r * 7919);
                    s.randomise(seeded, 1.0f);
                    setName_(factoryNames[r - 1]);
                }
            });
    }
    void askName() { nameBox.setText("My noise", false); nameBox.setVisible(true); nameBox.grabKeyboardFocus(); nameBox.selectAll(); }
    void save(const String& n)
    {
        if (n.isEmpty()) return;
        setName_(n);
        if (auto xml = s.state.copyState().createXml()) xml->writeTo(userDir().getChildFile(n + ".mmpreset"));
    }
    void timerCallback() override
    {
        const float lv = s.level.load();
        if (seen != s.mutations.load()) { seen = s.mutations.load(); eye.blink = 8; }
        eye.open = eye.blink > 0 ? jmax(0.04f, std::abs(eye.blink - 4) / 4.0f) : 1.0f;
        if (eye.blink > 0) --eye.blink;
        eye.wide += (5 + 30 * jmin(1.0f, lv) - eye.wide) * 0.35f;
        eye.look = 8 * std::sin(Time::getMillisecondCounter() * 0.0007f);
        eye.repaint();
        panel.scope.erase(panel.scope.begin()); panel.scope.push_back(jmin(1.0f, lv));
        panel.repaint(100, 230, 1620, 100); panel.repaint(680, 60, 420, 70); panel.repaint(1525, 84, 180, 56);
        rateBtn->setButtonText("RATE " + s.state.getParameter("rate")->getCurrentValueAsText());
        for (int i = 0; i < 16; ++i) stepBtn[i]->setAlpha(s.stepShown == i ? 0.45f : 1.0f);
        if (! pitchW.isMouseButtonDown()) pitchW.setValue(s.uiBend.load(), dontSendNotification);
        if (! modW.isMouseButtonDown()) modW.setValue(s.uiWheel.load(), dontSendNotification);
    }
};

AudioProcessorEditor* Synth::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Synth(); }
