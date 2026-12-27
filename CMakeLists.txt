cmake_minimum_required(VERSION 3.22)
project(MonoSynth VERSION 1.0.0)
set(CMAKE_CXX_STANDARD 17)
include(FetchContent)
FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 8.0.4 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(JUCE)
juce_add_plugin(MonoSynth PRODUCT_NAME "MY NOIZ" COMPANY_NAME "My Audio"
  PLUGIN_MANUFACTURER_CODE Myau PLUGIN_CODE Noi1
  IS_SYNTH TRUE NEEDS_MIDI_INPUT TRUE FORMATS VST3 Standalone)
juce_add_binary_data(Art SOURCES Assets/bg.jpg Assets/knob.png)
target_sources(MonoSynth PRIVATE Source/Synth.cpp)
target_compile_definitions(MonoSynth PUBLIC JUCE_VST3_CAN_REPLACE_VST2=0 JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)
target_link_libraries(MonoSynth PRIVATE Art juce::juce_audio_utils PUBLIC juce::juce_recommended_config_flags)
