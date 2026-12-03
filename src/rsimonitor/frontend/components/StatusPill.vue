<template><span :class="[pill ? 'pill' : 'status', 'tone-' + statusTone(status)]">{{ statusName(status) }}</span></template>
<script setup>
import {statusName, statusTone} from '../app/format.js';
defineProps({status: {type: String, default: 'unknown'}, pill: {type: Boolean, default: false}});
</script>
