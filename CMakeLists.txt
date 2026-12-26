cmake_minimum_required(VERSION 3.22)
project(KJSynth VERSION 0.2.0)
set(CMAKE_CXX_STANDARD 17)
include(FetchContent)
FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 8.0.4)
FetchContent_MakeAvailable(JUCE)
juce_add_plugin(KJSynth
  PRODUCT_NAME "KJ-SYNTH" COMPANY_NAME "KJ"
  PLUGIN_MANUFACTURER_CODE Kjkj PLUGIN_CODE Kjs1
  FORMATS VST3 AU Standalone
  IS_SYNTH TRUE NEEDS_MIDI_INPUT TRUE)
juce_generate_juce_header(KJSynth)
target_sources(KJSynth PRIVATE Source/Plugin.cpp)
target_compile_definitions(KJSynth PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(KJSynth PRIVATE juce::juce_audio_utils juce::juce_dsp PUBLIC juce::juce_recommended_config_flags)
