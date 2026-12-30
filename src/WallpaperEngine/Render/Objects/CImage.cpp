#include "CImage.h"

#include "CRenderable.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <iterator>
#include <optional>
#include <sstream>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/rotate_vector.hpp>
#undef GLM_ENABLE_EXPERIMENTAL

#include "WallpaperEngine/Data/Model/DynamicValue.h"
#include "WallpaperEngine/Data/Model/Material.h"
#include "WallpaperEngine/Data/Model/Object.h"
#include "WallpaperEngine/Data/Model/UserSetting.h"
#include "WallpaperEngine/Data/Parsers/MaterialParser.h"
#include "WallpaperEngine/Data/Utils/BinaryReader.h"
#include "WallpaperEngine/Data/Utils/MemoryStream.h"
#include "WallpaperEngine/Logging/Log.h"

using namespace WallpaperEngine;
using namespace WallpaperEngine::Render::Objects;
using namespace WallpaperEngine::Render::Objects::Effects;
using namespace WallpaperEngine::Data::Parsers;
using namespace WallpaperEngine::Data::Builders;
using namespace WallpaperEngine::Data::Utils;

namespace {
glm::vec2 rotateVec2 (const glm::vec2& value, float angle) {
    const float cosAngle = std::cos (angle);
    const float sinAngle = std::sin (angle);
    return { value.x * cosAngle - value.y * sinAngle, value.x * sinAngle + value.y * cosAngle };
}

bool isMagentaNeonTint (const glm::vec3& color) { return color.r > 0.55f && color.g < 0.25f && color.b > 0.45f; }

std::optional<glm::vec3> findMagentaCompositeTint (const Image& image, const std::vector<int>& skippedEffectIds) {
    for (const auto& effect : image.effects) {
	if (std::find (skippedEffectIds.begin (), skippedEffectIds.end (), static_cast<int> (effect->id))
	    != skippedEffectIds.end ()) {
	    continue;
	}
	if (!effect->visible->value->getBool ()) {
	    continue;
	}

	for (const auto& passOverride : effect->passOverrides) {
	    const auto compositeCombo = passOverride->combos.find ("COMPOSITE");
	    if (compositeCombo == passOverride->combos.end () || compositeCombo->second != 2) {
		continue;
	    }

	    const auto compositeColor = passOverride->constants.find ("compositecolor");
	    if (compositeColor == passOverride->constants.end () || compositeColor->second == nullptr
		|| compositeColor->second->value == nullptr) {
		continue;
	    }

	    const auto tint = compositeColor->second->value->getVec3 ();
	    if (isMagentaNeonTint (tint)) {
		return tint;
	    }
	}
    }

    return std::nullopt;
}

struct PuppetMeshBlock {
    size_t headerOffset = 0;
    uint32_t vertexBytes = 0;
    uint32_t indexBytes = 0;
};

std::optional<PuppetMeshBlock> findPuppetMeshBlock (
    const BinaryReader& reader, size_t markerSize, size_t mdlsOffset, size_t meshHeaderSize, size_t vertexStride
) {
    for (size_t offset = markerSize; offset + meshHeaderSize + sizeof (uint32_t) < mdlsOffset; offset++) {
	reader.base ().seekg (static_cast<std::streamoff> (offset + sizeof (uint32_t)), std::ios::beg);
	const uint32_t candidateVertexBytes = reader.nextUInt32 ();
	const size_t verticesOffset = offset + meshHeaderSize;
	const size_t indexLengthOffset = verticesOffset + candidateVertexBytes;

	if (candidateVertexBytes == 0 || candidateVertexBytes % vertexStride != 0
	    || indexLengthOffset + sizeof (uint32_t) > mdlsOffset) {
	    continue;
	}

	reader.base ().seekg (static_cast<std::streamoff> (indexLengthOffset), std::ios::beg);
	const uint32_t candidateIndexBytes = reader.nextUInt32 ();
	const size_t indicesOffset = indexLengthOffset + sizeof (uint32_t);
	if (candidateIndexBytes == 0 || candidateIndexBytes % (sizeof (uint16_t) * 3) != 0
	    || indicesOffset + candidateIndexBytes > mdlsOffset) {
	    continue;
	}

	return PuppetMeshBlock { .headerOffset = offset,
				 .vertexBytes = candidateVertexBytes,
				 .indexBytes = candidateIndexBytes };
    }

    return std::nullopt;
}
}

CImage::ResolvedTransform CImage::localTransform (const Object& object) {
    glm::vec3 origin = object.origin->value->getVec3 ();
    glm::vec3 scale = glm::vec3 (1.0f);
    float angle = 0.0f;

    if (object.is<Image> ()) {
	const auto* image = object.as<Image> ();
	scale = image->scale->value->getVec3 ();
	angle = image->angles->value->getVec3 ().z;
    } else if (object.is<Text> ()) {
	const auto* text = object.as<Text> ();
	scale = text->scale->value->getVec3 ();
    } else {
	scale = object.groupScale->value->getVec3 ();
	angle = object.groupAngles->value->getVec3 ().z;
    }

    return { origin, scale, angle };
}

CImage::ResolvedTransform CImage::resolveTransform (const Object& object) const {
    constexpr int kMaxParentDepth = 32;

    // Walk up the parent chain leaf-first, bounded by kMaxParentDepth to guard
    // against cycles. chain[0] is the requested object; the last entry is the root.
    const Object* chain[kMaxParentDepth + 1];
    int count = 0;
    const Object* current = &object;
    chain[count++] = current;

    while (current->parent.has_value ()) {
	if (count > kMaxParentDepth) {
	    sLog.error ("Parent transform chain is too deep; possible cycle at object id=", current->id);
	    break;
	}
	const auto* parentObject = this->getScene ().getObject (current->parent.value ());
	if (parentObject == nullptr) {
	    break;
	}
	current = &parentObject->getObject ();
	chain[count++] = current;
    }

    // Accumulate top-down: the root's local transform is already its resolved
    // transform, then fold each child onto its already-resolved parent.
    ResolvedTransform resolved = localTransform (*chain[count - 1]);
    for (int i = count - 2; i >= 0; --i) {
	ResolvedTransform local = localTransform (*chain[i]);
	if (chain[i]->attachment.has_value ()) {
	    const auto* parentRenderObj = this->getScene ().getObject (chain[i + 1]->id);
	    if (parentRenderObj != nullptr && parentRenderObj->is<CImage> ()) {
		glm::vec3 attPos (0.0f);
		float attAngle = 0.0f;
		if (parentRenderObj->as<CImage> ()->getAttachmentTransform (*chain[i]->attachment, attPos, attAngle)) {
		    const glm::vec2 rotatedLocal = rotateVec2 ({ local.origin.x, local.origin.y }, attAngle);
		    local.origin.x = attPos.x + rotatedLocal.x;
		    local.origin.y = attPos.y + rotatedLocal.y;
		    local.origin.z = attPos.z + local.origin.z;
		    local.angle += attAngle;
		}
	    }
	}
	const glm::vec2 offset
	    = rotateVec2 ({ local.origin.x * resolved.scale.x, local.origin.y * resolved.scale.y }, resolved.angle);
	local.origin.x = resolved.origin.x + offset.x;
	local.origin.y = resolved.origin.y + offset.y;
	local.origin.z = resolved.origin.z + local.origin.z * resolved.scale.z;
	resolved = { local.origin, local.scale * resolved.scale, local.angle + resolved.angle };
    }

    return resolved;
}

CImage::CImage (Wallpapers::CScene& scene, const Image& image) :
    CObject (scene, image), CRenderable (scene, image, *image.model->material), ScriptableObject (scene, image),
    m_sceneSpacePosition (GL_NONE), m_copySpacePosition (GL_NONE), m_passSpacePosition (GL_NONE),
    m_texcoordCopy (GL_NONE), m_texcoordPass (GL_NONE), m_modelViewProjectionScreen (),
    m_modelViewProjectionPass (glm::mat4 (1.0)), m_modelViewProjectionCopy (), m_modelViewProjectionScreenInverse (),
    m_modelViewProjectionPassInverse (glm::inverse (m_modelViewProjectionPass)), m_modelViewProjectionCopyInverse (),
    m_modelMatrix (), m_viewProjectionMatrix (), m_image (image), m_pos (), m_initialized (false) {
    // register any properties in use on this object
    this->registerProperty ("origin", *image.origin->value);
    this->registerProperty ("scale", *image.scale->value);
    this->registerProperty ("angles", *image.angles->value);
    this->registerProperty ("visible", *image.visible->value);
    this->registerProperty ("alpha", *image.alpha->value);
    this->registerProperty ("color", *image.color->value);
    this->registerProperty ("parallaxDepth", *image.parallaxDepth->value);

    // get scene width and height to calculate positions
    auto scene_width = static_cast<float> (scene.getWidth ());
    auto scene_height = static_cast<float> (scene.getHeight ());

    const auto transform = this->resolveTransform (this->getImage ());
    glm::vec3 origin = transform.origin;
    glm::vec2 size = this->getSize ();
    glm::vec3 scale = transform.scale;
    this->m_lastScale = scale;

    this->detectTexture ();

    // detect texture (if any)
    if (this->m_texture == nullptr) {
	if (this->m_image.model->solidlayer && size.x == 0.0f && size.y == 0.0f) {
	    size.x = scene_width;
	    size.y = scene_height;
	}
	// if (this->m_image->isSolid ()) // layer receives cursor events:
	// https://docs.wallpaperengine.io/en/scene/scenescript/reference/event/cursor.html same applies to effects
	// TODO: create a dummy texture of correct size, fbo constructors should be enough, but this should be properly
	// handled
	this->m_texture = std::make_shared<CFBO> (
	    "", TextureFormat_ARGB8888, TextureFlags_NoFlags, 1, size.x, size.y, size.x, size.y
	);
    }

    // If the wallpaper doesn't specify a size, fall back to the texture or model dimensions
    if ((size.x == 0.0f || size.y == 0.0f) && this->m_texture != nullptr) {
	size.x = static_cast<float> (this->m_texture->getRealWidth ());
	size.y = static_cast<float> (this->m_texture->getRealHeight ());
    } else if (
	(size.x == 0.0f || size.y == 0.0f) && this->getImage ().model->width.has_value ()
	&& this->getImage ().model->height.has_value ()
    ) {
	size.x = static_cast<float> (this->getImage ().model->width.value ());
	size.y = static_cast<float> (this->getImage ().model->height.value ());
    }

    // fullscreen layers should use the whole projection's size
    // TODO: WHAT SHOULD AUTOSIZE DO?
    if (this->getImage ().model->fullscreen) {
	size = { scene_width, scene_height };
	origin = { scene_width / 2, scene_height / 2, 0 };

	// TODO: CHANGE ALIGNMENT TOO?
    }
    this->m_size = size;
    this->applyParallaxOrigin (origin, scene_width, scene_height);

    glm::vec2 scaledSize = size * glm::vec2 (scale);

    // calculate the center and shift from there
    this->m_pos.x = origin.x - (scaledSize.x / 2);
    this->m_pos.w = origin.y + (scaledSize.y / 2);
    this->m_pos.z = origin.x + (scaledSize.x / 2);
    this->m_pos.y = origin.y - (scaledSize.y / 2);

    if (this->getImage ().alignment.find ("top") != std::string::npos) {
	this->m_pos.y -= scaledSize.y / 2;
	this->m_pos.w -= scaledSize.y / 2;
    } else if (this->getImage ().alignment.find ("bottom") != std::string::npos) {
	this->m_pos.y += scaledSize.y / 2;
	this->m_pos.w += scaledSize.y / 2;
    }

    if (this->getImage ().alignment.find ("left") != std::string::npos) {
	this->m_pos.x += scaledSize.x / 2;
	this->m_pos.z += scaledSize.x / 2;
    } else if (this->getImage ().alignment.find ("right") != std::string::npos) {
	this->m_pos.x -= scaledSize.x / 2;
	this->m_pos.z -= scaledSize.x / 2;
    }

    // wallpaper engine
    this->m_pos.x -= scene_width / 2;
    this->m_pos.y = scene_height / 2 - this->m_pos.y;
    this->m_pos.z -= scene_width / 2;
    this->m_pos.w = scene_height / 2 - this->m_pos.w;

    // register both FBOs into the scene
    std::ostringstream nameA, nameB;

    // TODO: determine when _rt_imageLayerComposite and _rt_imageLayerAlbedo is used
    nameA << "_rt_imageLayerComposite_" << this->getImage ().id << "_a";
    nameB << "_rt_imageLayerComposite_" << this->getImage ().id << "_b";

    this->m_currentMainFBO = this->m_mainFBO = scene.create (
	nameA.str (), TextureFormat_ARGB8888, this->m_texture->getFlags (), 1, { size.x, size.y }, { size.x, size.y }
    );
    this->m_currentSubFBO = this->m_subFBO = scene.create (
	nameB.str (), TextureFormat_ARGB8888, this->m_texture->getFlags (), 1, { size.x, size.y }, { size.x, size.y }
    );

    // build a list of vertices, these might need some change later (or maybe invert the camera)
    GLfloat sceneSpacePosition[] = { this->m_pos.x, this->m_pos.y, 0.0f, this->m_pos.x, this->m_pos.w, 0.0f,
				     this->m_pos.z, this->m_pos.y, 0.0f, this->m_pos.z, this->m_pos.y, 0.0f,
				     this->m_pos.x, this->m_pos.w, 0.0f, this->m_pos.z, this->m_pos.w, 0.0f };

    float width = 1.0f;
    float height = 1.0f;

    if (this->getTexture ()->isAnimated ()) {
	// animated images use different coordinates as they're essentially a texture atlas
	width = static_cast<float> (this->getTexture ()->getRealWidth ())
	    / static_cast<float> (this->getTexture ()->getTextureWidth (0));
	height = static_cast<float> (this->getTexture ()->getRealHeight ())
	    / static_cast<float> (this->getTexture ()->getTextureHeight (0));
    }
    // calculate the correct texCoord limits for the texture based on the texture screen size and real size
    else if (
	this->getTexture () != nullptr
	&& (this->getTexture ()->getTextureWidth (0) != this->getTexture ()->getRealWidth ()
	    || this->getTexture ()->getTextureHeight (0) != this->getTexture ()->getRealHeight ())
    ) {
	// Account for padding in non-power-of-two textures: clamp UVs to the real content
	width = static_cast<float> (this->getTexture ()->getRealWidth ())
	    / static_cast<float> (this->getTexture ()->getTextureWidth (0));
	height = static_cast<float> (this->getTexture ()->getRealHeight ())
	    / static_cast<float> (this->getTexture ()->getTextureHeight (0));
    }

    // TODO: RECALCULATE THESE POSITIONS FOR PASSTHROUGH SO THEY TAKE THE RIGHT PART OF THE TEXTURE
    float x = 0.0f;
    float y = 0.0f;

    if (this->getTexture ()->isAnimated ()) {
	// animations should be copied completely
	x = 0.0f;
	y = 0.0f;
	width = 1.0f;
	height = 1.0f;
    }

    GLfloat realWidth = size.x;
    GLfloat realHeight = size.y;
    GLfloat realX = 0.0;
    GLfloat realY = 0.0;

    if (this->getImage ().model->passthrough) {
	// Passthrough shaders fill the destination FBO from texcoords and sample the scene using positions.
	// Keep the destination quad full-screen in local FBO space, but pass scene-space positions through.
	x = 0.0f;
	y = 0.0f;
	width = 1.0f;
	height = 1.0f;
	realX = this->m_pos.x;
	realY = this->m_pos.w;
	realWidth = this->m_pos.z;
	realHeight = this->m_pos.y;

	if (this->getImage ().model->fullscreen) {
	    realX = -1.0;
	    realY = -1.0;
	    realWidth = 1.0;
	    realHeight = 1.0;
	}
    }

    GLfloat texcoordCopy[] = { x, height, x, y, width, height, width, height, x, y, width, y };

    GLfloat copySpacePosition[] = { realX,     realHeight, 0.0f, realX, realY, 0.0f, realWidth, realHeight, 0.0f,
				    realWidth, realHeight, 0.0f, realX, realY, 0.0f, realWidth, realY,      0.0f };

    GLfloat texcoordPass[] = { 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f };

    GLfloat passSpacePosition[]
	= { -1.0, 1.0, 0.0f, -1.0, -1.0, 0.0f, 1.0, 1.0, 0.0f, 1.0, 1.0, 0.0f, -1.0, -1.0, 0.0f, 1.0, -1.0, 0.0f };

    // bind vertex list to the openGL buffers
    glGenBuffers (1, &this->m_sceneSpacePosition);
    glBindBuffer (GL_ARRAY_BUFFER, this->m_sceneSpacePosition);
    glBufferData (GL_ARRAY_BUFFER, sizeof (sceneSpacePosition), sceneSpacePosition, GL_STATIC_DRAW);

    glGenBuffers (1, &this->m_copySpacePosition);
    glBindBuffer (GL_ARRAY_BUFFER, this->m_copySpacePosition);
    glBufferData (GL_ARRAY_BUFFER, sizeof (copySpacePosition), copySpacePosition, GL_STATIC_DRAW);

    // bind pass' vertex list to the openGL buffers
    glGenBuffers (1, &this->m_passSpacePosition);
    glBindBuffer (GL_ARRAY_BUFFER, this->m_passSpacePosition);
    glBufferData (GL_ARRAY_BUFFER, sizeof (passSpacePosition), passSpacePosition, GL_STATIC_DRAW);

    glGenBuffers (1, &this->m_texcoordCopy);
    glBindBuffer (GL_ARRAY_BUFFER, this->m_texcoordCopy);
    glBufferData (GL_ARRAY_BUFFER, sizeof (texcoordCopy), texcoordCopy, GL_STATIC_DRAW);

    glGenBuffers (1, &this->m_texcoordPass);
    glBindBuffer (GL_ARRAY_BUFFER, this->m_texcoordPass);
    glBufferData (GL_ARRAY_BUFFER, sizeof (texcoordPass), texcoordPass, GL_STATIC_DRAW);

    this->m_hasPuppetMesh = this->loadPuppetMesh (size);

    // compute the center of the image in scene space for rotation
    this->m_sceneCenter
	= glm::vec3 ((this->m_pos.x + this->m_pos.z) / 2.0f, (this->m_pos.y + this->m_pos.w) / 2.0f, 0.0f);

    this->m_modelViewProjectionScreen
	= this->getScene ().getCamera ().getProjection () * this->getScene ().getCamera ().getLookAt ();

    if (this->getImage ().model->passthrough) {
	this->m_modelViewProjectionCopy = this->m_modelViewProjectionScreen;
    } else {
	this->m_modelViewProjectionCopy = glm::ortho<float> (0.0, size.x, 0.0, size.y);
    }
    this->m_modelViewProjectionCopyInverse = glm::inverse (this->m_modelViewProjectionCopy);
    this->m_modelMatrix = glm::ortho<float> (0.0, size.x, 0.0, size.y);
    if (!this->getImage ().model->passthrough && size.x > 0.0f && size.y > 0.0f
	&& std::abs (this->m_pos.z - this->m_pos.x) > 1e-4f && std::abs (this->m_pos.y - this->m_pos.w) > 1e-4f) {
	glm::mat4 copyToWorld (1.0f);
	copyToWorld = glm::translate (copyToWorld, glm::vec3 (this->m_pos.x, this->m_pos.w, 0.0f));
	copyToWorld = glm::scale (
	    copyToWorld,
	    glm::vec3 ((this->m_pos.z - this->m_pos.x) / size.x, (this->m_pos.y - this->m_pos.w) / size.y, 1.0f)
	);
	this->m_copyWorldModelMatrix = copyToWorld;
	this->m_copyWorldViewProjectionMatrix = this->m_modelViewProjectionCopy * glm::inverse (copyToWorld);
    } else {
	this->m_copyWorldModelMatrix = this->m_modelMatrix;
	this->m_copyWorldViewProjectionMatrix = this->m_viewProjectionMatrix;
    }
    this->m_viewProjectionMatrix = glm::mat4 (1.0);

    // ensure the input texture is marked as used
    // this makes video playback start if it's not already
    this->m_texture->incrementUsageCount ();
}

CImage::~CImage () {
    this->m_texture->decrementUsageCount ();

    // delete passes first as they depend on the image's data
    for (auto* pass : this->m_passes) {
	delete pass;
    }

    this->m_passes.clear ();

    // free any gl resources
    glDeleteBuffers (1, &this->m_sceneSpacePosition);
    glDeleteBuffers (1, &this->m_copySpacePosition);
    glDeleteBuffers (1, &this->m_passSpacePosition);
    glDeleteBuffers (1, &this->m_texcoordCopy);
    glDeleteBuffers (1, &this->m_texcoordPass);
    if (this->m_puppetSpacePosition != GL_NONE) {
	glDeleteBuffers (1, &this->m_puppetSpacePosition);
    }
    if (this->m_puppetTexCoord != GL_NONE) {
	glDeleteBuffers (1, &this->m_puppetTexCoord);
    }
    if (this->m_puppetIndices != GL_NONE) {
	glDeleteBuffers (1, &this->m_puppetIndices);
    }
}

bool CImage::loadPuppetMesh (const glm::vec2& size) {
    if (!this->getImage ().model->puppet.has_value ()) {
	return false;
    }

    try {
	const auto stream = this->getScene ().getScene ().project.assetLocator->read (*this->getImage ().model->puppet);
	std::vector<char> data { std::istreambuf_iterator<char> (*stream), std::istreambuf_iterator<char> () };

	constexpr size_t markerSize = 9;
	constexpr size_t meshHeaderSize = sizeof (uint32_t) * 2;

	const std::string puppetVersion
	    = data.size () >= markerSize ? std::string (data.data (), strlen ("MDLV0021")) : "";
	if (puppetVersion != "MDLV0013" && puppetVersion != "MDLV0014" && puppetVersion != "MDLV0016"
	    && puppetVersion != "MDLV0017" && puppetVersion != "MDLV0019" && puppetVersion != "MDLV0021"
	    && puppetVersion != "MDLV0023") {
	    sLog.error ("Unsupported puppet model header ", puppetVersion, " in ", *this->getImage ().model->puppet);
	    return false;
	}

	const bool isCompact52
	    = (puppetVersion == "MDLV0013" || puppetVersion == "MDLV0014" || puppetVersion == "MDLV0016");
	const size_t vertexStride = isCompact52 ? 52 : 80;
	const size_t positionOffset = 0;
	const size_t boneIndicesOffset = isCompact52 ? 12 : 40;
	const size_t boneWeightsOffset = isCompact52 ? 28 : 56;
	const size_t uvOffset = isCompact52 ? 44 : 72;

	const size_t mdlsOffset = [&data] () -> size_t {
	    for (size_t offset = markerSize; offset + strlen ("MDLS") < data.size (); offset++) {
		if (std::memcmp (data.data () + offset, "MDLS", strlen ("MDLS")) == 0) {
		    return offset;
		}
	    }
	    return data.size ();
	}();

	auto meshBuffer = std::make_unique<char[]> (data.size ());
	std::copy (data.begin (), data.end (), meshBuffer.get ());
	const BinaryReader reader (std::make_shared<MemoryStream> (std::move (meshBuffer), data.size ()));
	const auto meshBlock = findPuppetMeshBlock (reader, markerSize, mdlsOffset, meshHeaderSize, vertexStride);
	if (!meshBlock.has_value ()) {
	    sLog.error ("Could not find a usable MDLV mesh block in ", *this->getImage ().model->puppet);
	    return false;
	}

	const size_t vertexCount = meshBlock->vertexBytes / vertexStride;
	const size_t verticesOffset = meshBlock->headerOffset + meshHeaderSize;
	const size_t indicesOffset = verticesOffset + meshBlock->vertexBytes + sizeof (uint32_t);
	const size_t indexCount = meshBlock->indexBytes / sizeof (uint16_t);
	std::vector<GLfloat> texcoords;
	std::vector<GLushort> indices;

	this->m_puppetRawPositions.clear ();
	this->m_puppetRawPositions.reserve (vertexCount * 3);
	this->m_puppetBoneIndices.clear ();
	this->m_puppetBoneIndices.reserve (vertexCount);
	this->m_puppetBoneWeights.clear ();
	this->m_puppetBoneWeights.reserve (vertexCount);
	this->m_puppetRawIndices.clear ();
	this->m_puppetBones.clear ();
	this->m_puppetAnimations.clear ();
	this->m_puppetIndicesFiltered = false;
	texcoords.reserve (vertexCount * 2);
	indices.reserve (indexCount);

	for (size_t index = 0; index < vertexCount; index++) {
	    const size_t vertexOffset = verticesOffset + index * vertexStride;
	    reader.base ().seekg (static_cast<std::streamoff> (vertexOffset + positionOffset), std::ios::beg);
	    const float x = reader.nextFloat ();
	    const float y = reader.nextFloat ();
	    const float z = reader.nextFloat ();
	    reader.base ().seekg (static_cast<std::streamoff> (vertexOffset + boneIndicesOffset), std::ios::beg);
	    const uint32_t bi0 = reader.nextUInt32 ();
	    const uint32_t bi1 = reader.nextUInt32 ();
	    const uint32_t bi2 = reader.nextUInt32 ();
	    const uint32_t bi3 = reader.nextUInt32 ();
	    reader.base ().seekg (static_cast<std::streamoff> (vertexOffset + boneWeightsOffset), std::ios::beg);
	    const float bw0 = reader.nextFloat ();
	    const float bw1 = reader.nextFloat ();
	    const float bw2 = reader.nextFloat ();
	    const float bw3 = reader.nextFloat ();
	    reader.base ().seekg (static_cast<std::streamoff> (vertexOffset + uvOffset), std::ios::beg);
	    const float u = reader.nextFloat ();
	    const float v = reader.nextFloat ();

	    this->m_puppetRawPositions.push_back (x);
	    this->m_puppetRawPositions.push_back (y);
	    this->m_puppetRawPositions.push_back (z);
	    this->m_puppetBoneIndices.emplace_back (bi0, bi1, bi2, bi3);
	    this->m_puppetBoneWeights.emplace_back (bw0, bw1, bw2, bw3);
	    texcoords.push_back (u);
	    texcoords.push_back (v);
	}

	reader.base ().seekg (static_cast<std::streamoff> (indicesOffset), std::ios::beg);
	for (size_t index = 0; index < indexCount; index++) {
	    uint16_t value = 0;
	    reader.next (reinterpret_cast<char*> (&value), sizeof (value));
	    if (value >= vertexCount) {
		sLog.error ("Invalid puppet mesh index ", value, " in ", *this->getImage ().model->puppet);
		return false;
	    }
	    indices.push_back (value);
	}

	this->m_puppetRawIndices = indices;
	this->parsePuppetSkeletonAndAnimations (data, mdlsOffset);

	glGenBuffers (1, &this->m_puppetTexCoord);
	glBindBuffer (GL_ARRAY_BUFFER, this->m_puppetTexCoord);
	glBufferData (GL_ARRAY_BUFFER, texcoords.size () * sizeof (GLfloat), texcoords.data (), GL_STATIC_DRAW);

	glGenBuffers (1, &this->m_puppetIndices);
	glBindBuffer (GL_ELEMENT_ARRAY_BUFFER, this->m_puppetIndices);
	glBufferData (GL_ELEMENT_ARRAY_BUFFER, indices.size () * sizeof (GLushort), indices.data (), GL_DYNAMIC_DRAW);

	this->m_puppetIndexCount = static_cast<GLsizei> (indices.size ());
	if (!this->m_puppetBones.empty ()) {
	    this->updatePuppetAnimation (size);
	} else {
	    this->updatePuppetPositionBuffer (size);
	}

	sLog.out (
	    "Loaded puppet mesh ", *this->getImage ().model->puppet, " version=", puppetVersion,
	    " vertices=", vertexCount, " indices=", this->m_puppetIndexCount, " bones=", this->m_puppetBones.size (),
	    " animations=", this->m_puppetAnimations.size ()
	);

	return true;
    } catch (const std::exception& ex) {
	sLog.error ("Could not load puppet mesh ", *this->getImage ().model->puppet, ": ", ex.what ());
	return false;
    }
}

void CImage::parsePuppetSkeletonAndAnimations (const std::vector<char>& data, size_t mdlsOffset) {
    this->m_puppetAttachments.clear ();
    this->m_puppetWorldAnim.clear ();

    auto readCString = [&data] (size_t& pos, std::string& out) -> bool {
	if (pos >= data.size ()) {
	    return false;
	}
	const void* nul = std::memchr (data.data () + pos, '\0', data.size () - pos);
	if (nul == nullptr) {
	    return false;
	}
	const size_t end = static_cast<const char*> (nul) - data.data ();
	out.assign (data.data () + pos, end - pos);
	pos = end + 1;
	return true;
    };

    auto readPod = [&data] (size_t& pos, auto& out) -> bool {
	if (pos + sizeof (out) > data.size ()) {
	    return false;
	}
	std::memcpy (&out, data.data () + pos, sizeof (out));
	pos += sizeof (out);
	return true;
    };

    if (mdlsOffset >= data.size ()) {
	return;
    }

    size_t pos = mdlsOffset;
    std::string mdlsVer;
    uint32_t secEnd = 0;
    uint32_t boneCount = 0;
    if (!readCString (pos, mdlsVer) || !readPod (pos, secEnd) || !readPod (pos, boneCount) || boneCount == 0
	|| boneCount > 4096) {
	return;
    }

    this->m_puppetBones.resize (boneCount);
    for (uint32_t bi = 0; bi < boneCount; ++bi) {
	std::string boneName;
	uint32_t unk = 0;
	int32_t parent = -1;
	uint32_t matBytes = 0;
	if (!readCString (pos, boneName) || !readPod (pos, unk) || !readPod (pos, parent) || !readPod (pos, matBytes)) {
	    this->m_puppetBones.clear ();
	    return;
	}
	glm::mat4 bindLocal (1.0f);
	if (pos + matBytes > data.size ()) {
	    this->m_puppetBones.clear ();
	    return;
	}
	if (matBytes == 64) {
	    std::memcpy (&bindLocal[0][0], data.data () + pos, 64);
	}
	pos += matBytes;
	std::string boneJson;
	if (!readCString (pos, boneJson)) {
	    this->m_puppetBones.clear ();
	    return;
	}

	auto& bone = this->m_puppetBones[bi];
	bone.parent = (parent >= 0 && static_cast<uint32_t> (parent) < boneCount) ? parent : -1;
	bone.bindLocal = bindLocal;
	bone.restLocal = bindLocal;
    }

    // Rest pose matrices in MDLS0002 tail (uint16_t ikCount + ikCount*73B + uint8_t hasRest + boneCount*64B)
    uint32_t ikCount = 0;
    if (pos + 2 <= secEnd && secEnd <= data.size ()) {
	uint16_t rawIkCount = 0;
	std::memcpy (&rawIkCount, data.data () + pos, sizeof (rawIkCount));
	const size_t restFlagOffset = pos + 2 + static_cast<size_t> (rawIkCount) * 73;
	if (restFlagOffset + 1 + static_cast<size_t> (boneCount) * 64 <= secEnd
	    && static_cast<uint8_t> (data[restFlagOffset]) == 1) {
	    ikCount = rawIkCount;
	    const size_t restStart = restFlagOffset + 1;
	    for (uint32_t bi = 0; bi < boneCount; ++bi) {
		std::memcpy (&this->m_puppetBones[bi].restLocal[0][0], data.data () + restStart + bi * 64, 64);
	    }
	}
    }

    // Compute world bind matrices and inverse bind matrices (handle arbitrary parent order)
    std::vector<glm::mat4> worldBind (boneCount, glm::mat4 (1.0f));
    std::vector<uint8_t> computed (boneCount, 0);
    std::function<glm::mat4 (uint32_t)> computeWorldBind = [&] (uint32_t idx) -> glm::mat4 {
	if (computed[idx] != 0) {
	    return worldBind[idx];
	}
	computed[idx] = 2; // cycle guard
	const auto& bone = this->m_puppetBones[idx];
	glm::mat4 w = bone.bindLocal;
	if (bone.parent >= 0 && computed[static_cast<uint32_t> (bone.parent)] != 2) {
	    w = computeWorldBind (static_cast<uint32_t> (bone.parent)) * bone.bindLocal;
	}
	worldBind[idx] = w;
	computed[idx] = 1;
	return w;
    };

    for (uint32_t bi = 0; bi < boneCount; ++bi) {
	auto& bone = this->m_puppetBones[bi];
	bone.invBindWorld = glm::inverse (computeWorldBind (bi));

	// Decompose restLocal into (restPos, restRot, restScale) matching T * Rz * Ry * Rx * S
	const glm::mat4& m = bone.restLocal;
	bone.restPos = glm::vec3 (m[3]);
	float sx = glm::length (glm::vec3 (m[0]));
	float sy = glm::length (glm::vec3 (m[1]));
	float sz = glm::length (glm::vec3 (m[2]));
	if (sx < 1e-6f) {
	    sx = 1.0f;
	}
	if (sy < 1e-6f) {
	    sy = 1.0f;
	}
	if (sz < 1e-6f) {
	    sz = 1.0f;
	}
	if (glm::determinant (glm::mat3 (m)) < 0.0f) {
	    sx = -sx;
	}
	bone.restScale = glm::vec3 (sx, sy, sz);

	const glm::mat3 r (glm::vec3 (m[0]) / sx, glm::vec3 (m[1]) / sy, glm::vec3 (m[2]) / sz);
	const float ry = std::asin (std::clamp (-r[0][2], -1.0f, 1.0f));
	float rx = 0.0f;
	float rz = 0.0f;
	if (std::abs (std::cos (ry)) > 1e-5f) {
	    rx = std::atan2 (r[1][2], r[2][2]);
	    rz = std::atan2 (r[0][1], r[0][0]);
	} else {
	    rx = std::atan2 (-r[2][1], r[1][1]);
	    rz = 0.0f;
	}
	bone.restRot = glm::vec3 (rx, ry, rz);
    }

    // Initialize attachment world transforms to rest-pose world matrices
    {
	std::vector<glm::mat4> worldRest (boneCount, glm::mat4 (1.0f));
	std::vector<uint8_t> restComputed (boneCount, 0);
	std::function<glm::mat4 (uint32_t)> computeWorldRest = [&] (uint32_t idx) -> glm::mat4 {
	    if (restComputed[idx] != 0) {
		return worldRest[idx];
	    }
	    restComputed[idx] = 2;
	    const auto& bone = this->m_puppetBones[idx];
	    glm::mat4 w = bone.restLocal;
	    if (bone.parent >= 0 && restComputed[static_cast<uint32_t> (bone.parent)] != 2) {
		w = computeWorldRest (static_cast<uint32_t> (bone.parent)) * bone.restLocal;
	    }
	    worldRest[idx] = w;
	    restComputed[idx] = 1;
	    return w;
	};
	this->m_puppetWorldAnim.resize (boneCount, glm::mat4 (1.0f));
	for (uint32_t bi = 0; bi < boneCount; ++bi) {
	    this->m_puppetWorldAnim[bi] = computeWorldRest (bi);
	}
    }

    // Locate MDLA section
    size_t mdlaOffset = std::string::npos;
    for (size_t offset = mdlsOffset + 4; offset + 4 <= data.size (); ++offset) {
	if (std::memcmp (data.data () + offset, "MDLA", 4) == 0) {
	    mdlaOffset = offset;
	    break;
	}
    }

    // Locate and parse optional MDAT0001 attachment section between MDLS and MDLA
    {
	const size_t searchEnd = (mdlaOffset != std::string::npos) ? mdlaOffset : data.size ();
	size_t mdatOffset = std::string::npos;
	for (size_t offset = mdlsOffset + 4; offset + 4 <= searchEnd; ++offset) {
	    if (std::memcmp (data.data () + offset, "MDAT", 4) == 0) {
		mdatOffset = offset;
		break;
	    }
	}
	if (mdatOffset != std::string::npos) {
	    size_t ap = mdatOffset;
	    std::string mdatVer;
	    uint32_t mdatSecEnd = 0;
	    uint16_t attCount = 0;
	    if (readCString (ap, mdatVer) && mdatVer == "MDAT0001" && readPod (ap, mdatSecEnd)
		&& readPod (ap, attCount)) {
		for (uint16_t ai = 0; ai < attCount; ++ai) {
		    uint16_t boneIndex = 0;
		    std::string attName;
		    glm::mat4 localMat (1.0f);
		    if (!readPod (ap, boneIndex) || !readCString (ap, attName) || ap + 64 > data.size ()) {
			break;
		    }
		    std::memcpy (&localMat[0][0], data.data () + ap, 64);
		    ap += 64;
		    this->m_puppetAttachments.push_back (PuppetAttachment {
			.name = std::move (attName),
			.boneIndex = boneIndex,
			.localMatrix = localMat,
		    });
		}
	    }
	}
    }

    if (mdlaOffset == std::string::npos) {
	return;
    }

    pos = mdlaOffset;
    std::string mdlaVer;
    if (!readCString (pos, mdlaVer)) {
	return;
    }
    bool hasExtraFlag = true;
    size_t footerSize = 0;
    if (mdlaVer == "MDLA0001" || mdlaVer == "MDLA0002") {
	hasExtraFlag = false;
	footerSize = 0;
    } else if (mdlaVer == "MDLA0003") {
	footerSize = 4;
    } else if (mdlaVer == "MDLA0004") {
	footerSize = 5;
    } else if (mdlaVer == "MDLA0005") {
	footerSize = 29;
    } else if (mdlaVer == "MDLA0006") {
	footerSize = 30;
    } else {
	sLog.error ("Unsupported puppet animation header ", mdlaVer, " in ", *this->getImage ().model->puppet);
	return;
    }

    uint32_t aSecEnd = 0;
    uint32_t animCount = 0;
    if (!readPod (pos, aSecEnd) || !readPod (pos, animCount) || animCount > 1024) {
	return;
    }

    for (uint32_t ai = 0; ai < animCount; ++ai) {
	uint32_t animId = 0;
	uint32_t unk = 0;
	std::string name;
	std::string mode;
	float fps = 30.0f;
	uint32_t frameCount = 0;
	uint32_t unk2 = 0;
	uint32_t trackBoneCount = 0;

	if (!readPod (pos, animId) || !readPod (pos, unk) || !readCString (pos, name) || !readCString (pos, mode)
	    || !readPod (pos, fps) || !readPod (pos, frameCount) || !readPod (pos, unk2)
	    || !readPod (pos, trackBoneCount)) {
	    sLog.error ("Truncated MDLA animation header ", ai, " in ", *this->getImage ().model->puppet);
	    return;
	}

	PuppetAnimation anim;
	anim.id = static_cast<int> (animId);
	anim.mode = std::move (mode);
	anim.fps = (fps > 0.0f) ? fps : 30.0f;
	anim.frameCount = frameCount;
	anim.boneTracks.resize (trackBoneCount);
	anim.boneTrackMuted.resize (trackBoneCount, 0);

	for (uint32_t bi = 0; bi < trackBoneCount; ++bi) {
	    uint32_t tUnk = 0;
	    uint32_t tBytes = 0;
	    if (!readPod (pos, tUnk) || !readPod (pos, tBytes) || pos + tBytes > data.size ()) {
		sLog.error ("Truncated MDLA bone track ", bi, " in ", *this->getImage ().model->puppet);
		return;
	    }
	    anim.boneTrackMuted[bi] = (tUnk != 0) ? 1 : 0;
	    const size_t nFrames = tBytes / 36;
	    auto& track = anim.boneTracks[bi];
	    track.resize (nFrames);
	    for (size_t fi = 0; fi < nFrames; ++fi) {
		float vals[9] = {};
		std::memcpy (vals, data.data () + pos + fi * 36, 36);
		track[fi].pos = glm::vec3 (vals[0], vals[1], vals[2]);
		track[fi].rot = glm::vec3 (vals[3], vals[4], vals[5]);
		track[fi].scale = glm::vec3 (vals[6], vals[7], vals[8]);
	    }
	    pos += tBytes;
	}

	if (ikCount > 0) {
	    const uint32_t expectedTrackBytes = (frameCount + 1) * 36;
	    for (uint32_t ii = 0; ii < ikCount; ++ii) {
		if (pos + 8 > data.size ()) {
		    break;
		}
		uint32_t tUnk = 0;
		uint32_t tBytes = 0;
		std::memcpy (&tUnk, data.data () + pos, sizeof (tUnk));
		std::memcpy (&tBytes, data.data () + pos + 4, sizeof (tBytes));
		if (tUnk > 1 || tBytes != expectedTrackBytes || pos + 8 + tBytes > data.size ()) {
		    break;
		}
		pos += 8 + tBytes;
	    }
	}

	uint32_t extraUnk = 0;
	if (!readPod (pos, extraUnk)) {
	    return;
	}
	if (hasExtraFlag) {
	    uint8_t hasExtra = 0;
	    if (!readPod (pos, hasExtra)) {
		return;
	    }
	    if (hasExtra != 0) {
		anim.boneAlphaTracks.resize (trackBoneCount);
		for (uint32_t bi = 0; bi < trackBoneCount; ++bi) {
		    uint32_t eUnk = 0;
		    uint32_t eBytes = 0;
		    if (!readPod (pos, eUnk) || !readPod (pos, eBytes) || pos + eBytes > data.size ()) {
			sLog.error ("Truncated MDLA alpha track ", bi, " in ", *this->getImage ().model->puppet);
			return;
		    }
		    const size_t nVals = eBytes / sizeof (float);
		    auto& alphaTrack = anim.boneAlphaTracks[bi];
		    alphaTrack.resize (nVals);
		    if (nVals > 0) {
			std::memcpy (alphaTrack.data (), data.data () + pos, nVals * sizeof (float));
		    }
		    pos += eBytes;
		}
	    }
	    if (pos + footerSize <= data.size ()) {
		pos += footerSize;
	    }
	}
	this->m_puppetAnimations.push_back (std::move (anim));
    }
}

bool CImage::getAttachmentTransform (const std::string& name, glm::vec3& outOrigin, float& outAngle) const {
    for (const auto& att : this->m_puppetAttachments) {
	if (att.name != name) {
	    continue;
	}
	glm::mat4 worldAtt = att.localMatrix;
	if (att.boneIndex < this->m_puppetWorldAnim.size ()) {
	    worldAtt = this->m_puppetWorldAnim[att.boneIndex] * att.localMatrix;
	}
	outOrigin = glm::vec3 (worldAtt[3]);
	outAngle = std::atan2 (worldAtt[0][1], worldAtt[0][0]);
	return true;
    }
    return false;
}

void CImage::updatePuppetAnimation (const glm::vec2& size) {
    if (this->m_puppetBones.empty () || this->m_puppetRawPositions.empty ()) {
	this->updatePuppetPositionBuffer (size);
	return;
    }

    const size_t boneCount = this->m_puppetBones.size ();
    const size_t vertexCount = this->m_puppetRawPositions.size () / 3;

    std::vector<glm::vec3> curPos (boneCount);
    std::vector<glm::vec3> curRot (boneCount);
    std::vector<glm::vec3> curScale (boneCount);
    std::vector<float> boneAlpha (boneCount, 1.0f);

    for (size_t b = 0; b < boneCount; ++b) {
	curPos[b] = this->m_puppetBones[b].restPos;
	curRot[b] = this->m_puppetBones[b].restRot;
	curScale[b] = this->m_puppetBones[b].restScale;
    }

    const float time = this->getScene ().getTime ();
    bool anyActiveLayer = false;

    for (const auto& layer : this->m_image.animationLayers) {
	if (!layer->visible->value->getBool ()) {
	    continue;
	}
	const int animId = layer->animation->value->getInt ();
	const auto it = std::find_if (
	    this->m_puppetAnimations.begin (), this->m_puppetAnimations.end (),
	    [animId] (const PuppetAnimation& a) { return a.id == animId; }
	);
	if (it == this->m_puppetAnimations.end () || it->frameCount == 0) {
	    continue;
	}

	const float blend = std::clamp (layer->blend->value->getFloat (), 0.0f, 1.0f);
	if (blend <= 0.0f) {
	    continue;
	}

	const float rate = layer->rate->value->getFloat ();
	const auto& anim = *it;
	float f = time * rate * anim.fps;
	const float fc = static_cast<float> (anim.frameCount);

	if (anim.mode == "mirror") {
	    const float period = 2.0f * fc;
	    f = std::fmod (f, period);
	    if (f < 0.0f) {
		f += period;
	    }
	    if (f > fc) {
		f = period - f;
	    }
	} else if (anim.mode == "single") {
	    f = std::clamp (f, 0.0f, fc);
	} else {
	    f = std::fmod (f, fc);
	    if (f < 0.0f) {
		f += fc;
	    }
	}

	anyActiveLayer = true;
	const size_t trackCount = std::min (boneCount, anim.boneTracks.size ());
	for (size_t b = 0; b < trackCount; ++b) {
	    if (b < anim.boneTrackMuted.size () && anim.boneTrackMuted[b] != 0) {
		continue;
	    }
	    const auto& track = anim.boneTracks[b];
	    if (!track.empty ()) {
		const size_t f0 = std::min (static_cast<size_t> (std::floor (f)), track.size () - 1);
		const size_t f1 = std::min (f0 + 1, track.size () - 1);
		const float alpha = std::clamp (f - static_cast<float> (f0), 0.0f, 1.0f);

		const glm::vec3 sPos = glm::mix (track[f0].pos, track[f1].pos, alpha);
		const glm::vec3 sRot = glm::mix (track[f0].rot, track[f1].rot, alpha);
		const glm::vec3 sScale = glm::mix (track[f0].scale, track[f1].scale, alpha);

		if (layer->additive) {
		    curPos[b] += (sPos - this->m_puppetBones[b].restPos) * blend;
		    curRot[b] += (sRot - this->m_puppetBones[b].restRot) * blend;
		    curScale[b] += (sScale - this->m_puppetBones[b].restScale) * blend;
		} else {
		    curPos[b] = glm::mix (curPos[b], sPos, blend);
		    curRot[b] = glm::mix (curRot[b], sRot, blend);
		    curScale[b] = glm::mix (curScale[b], sScale, blend);
		}
	    }

	    if (!anim.boneAlphaTracks.empty () && b < anim.boneAlphaTracks.size ()
		&& !anim.boneAlphaTracks[b].empty ()) {
		const auto& aTrack = anim.boneAlphaTracks[b];
		const size_t f0 = std::min (static_cast<size_t> (std::floor (f)), aTrack.size () - 1);
		const size_t f1 = std::min (f0 + 1, aTrack.size () - 1);
		const float alpha = std::clamp (f - static_cast<float> (f0), 0.0f, 1.0f);
		const float sAlpha = glm::mix (aTrack[f0], aTrack[f1], alpha);
		boneAlpha[b] *= glm::mix (1.0f, sAlpha, blend);
	    }
	}
    }

    std::vector<glm::mat4> localAnim (boneCount);
    for (size_t b = 0; b < boneCount; ++b) {
	if (!anyActiveLayer) {
	    localAnim[b] = this->m_puppetBones[b].restLocal;
	} else {
	    glm::mat4 m (1.0f);
	    m = glm::translate (m, curPos[b]);
	    m = glm::rotate (m, curRot[b].z, glm::vec3 (0.0f, 0.0f, 1.0f));
	    m = glm::rotate (m, curRot[b].y, glm::vec3 (0.0f, 1.0f, 0.0f));
	    m = glm::rotate (m, curRot[b].x, glm::vec3 (1.0f, 0.0f, 0.0f));
	    m = glm::scale (m, curScale[b]);
	    localAnim[b] = m;
	}
    }

    std::vector<glm::mat4> worldAnim (boneCount, glm::mat4 (1.0f));
    std::vector<uint8_t> computed (boneCount, 0);
    std::function<glm::mat4 (size_t)> computeWorldAnim = [&] (size_t idx) -> glm::mat4 {
	if (computed[idx] != 0) {
	    return worldAnim[idx];
	}
	computed[idx] = 2;
	const int32_t parent = this->m_puppetBones[idx].parent;
	glm::mat4 w = localAnim[idx];
	if (parent >= 0 && computed[static_cast<size_t> (parent)] != 2) {
	    w = computeWorldAnim (static_cast<size_t> (parent)) * localAnim[idx];
	}
	worldAnim[idx] = w;
	computed[idx] = 1;
	return w;
    };

    std::vector<glm::mat4> skin (boneCount);
    for (size_t b = 0; b < boneCount; ++b) {
	skin[b] = computeWorldAnim (b) * this->m_puppetBones[b].invBindWorld;
    }
    this->m_puppetWorldAnim = worldAnim;

    std::vector<GLfloat> positions;
    positions.reserve (vertexCount * 3);
    std::vector<float> vertexAlpha (vertexCount, 1.0f);

    for (size_t v = 0; v < vertexCount; ++v) {
	const glm::vec4 raw (
	    this->m_puppetRawPositions[v * 3], this->m_puppetRawPositions[v * 3 + 1],
	    this->m_puppetRawPositions[v * 3 + 2], 1.0f
	);
	const glm::uvec4& bi = this->m_puppetBoneIndices[v];
	const glm::vec4& bw = this->m_puppetBoneWeights[v];

	glm::vec3 skinned (0.0f);
	float wSum = 0.0f;
	float aSum = 0.0f;
	for (int k = 0; k < 4; ++k) {
	    const float w = bw[k];
	    const uint32_t idx = bi[k];
	    if (w > 0.0f && idx < boneCount) {
		skinned += glm::vec3 (skin[idx] * raw) * w;
		aSum += boneAlpha[idx] * w;
		wSum += w;
	    }
	}

	if (wSum > 0.0f) {
	    skinned /= wSum;
	    vertexAlpha[v] = aSum / wSum;
	} else {
	    skinned = glm::vec3 (raw);
	    vertexAlpha[v] = 1.0f;
	}

	positions.push_back (this->m_sceneCenter.x + skinned.x * this->m_lastScale.x);
	positions.push_back (this->m_sceneCenter.y - skinned.y * this->m_lastScale.y);
	positions.push_back (skinned.z * this->m_lastScale.z);
    }

    if (this->m_puppetSpacePosition == GL_NONE) {
	glGenBuffers (1, &this->m_puppetSpacePosition);
    }
    glBindBuffer (GL_ARRAY_BUFFER, this->m_puppetSpacePosition);
    glBufferData (GL_ARRAY_BUFFER, positions.size () * sizeof (GLfloat), positions.data (), GL_DYNAMIC_DRAW);

    // Filter out triangles whose blended bone alpha dropped below 0.5 (e.g. blinking eyelids)
    bool anyHidden = false;
    for (float a : boneAlpha) {
	if (a < 0.5f) {
	    anyHidden = true;
	    break;
	}
    }

    if (anyHidden) {
	std::vector<GLushort> activeIndices;
	activeIndices.reserve (this->m_puppetRawIndices.size ());
	for (size_t i = 0; i + 2 < this->m_puppetRawIndices.size (); i += 3) {
	    const GLushort i0 = this->m_puppetRawIndices[i];
	    const GLushort i1 = this->m_puppetRawIndices[i + 1];
	    const GLushort i2 = this->m_puppetRawIndices[i + 2];
	    if ((vertexAlpha[i0] + vertexAlpha[i1] + vertexAlpha[i2]) >= 1.5f) {
		activeIndices.push_back (i0);
		activeIndices.push_back (i1);
		activeIndices.push_back (i2);
	    }
	}
	glBindBuffer (GL_ELEMENT_ARRAY_BUFFER, this->m_puppetIndices);
	glBufferData (
	    GL_ELEMENT_ARRAY_BUFFER, activeIndices.size () * sizeof (GLushort), activeIndices.data (), GL_DYNAMIC_DRAW
	);
	this->m_puppetIndexCount = static_cast<GLsizei> (activeIndices.size ());
	this->m_puppetIndicesFiltered = true;
    } else if (this->m_puppetIndicesFiltered) {
	glBindBuffer (GL_ELEMENT_ARRAY_BUFFER, this->m_puppetIndices);
	glBufferData (
	    GL_ELEMENT_ARRAY_BUFFER, this->m_puppetRawIndices.size () * sizeof (GLushort),
	    this->m_puppetRawIndices.data (), GL_DYNAMIC_DRAW
	);
	this->m_puppetIndexCount = static_cast<GLsizei> (this->m_puppetRawIndices.size ());
	this->m_puppetIndicesFiltered = false;
    }
}

void CImage::updatePuppetPositionBuffer (const glm::vec2& size) {
    if (this->m_puppetRawPositions.empty ()) {
	return;
    }

    std::vector<GLfloat> positions;
    positions.reserve (this->m_puppetRawPositions.size ());
    for (size_t index = 0; index + 2 < this->m_puppetRawPositions.size (); index += 3) {
	positions.push_back (this->m_sceneCenter.x + this->m_puppetRawPositions[index] * this->m_lastScale.x);
	positions.push_back (this->m_sceneCenter.y - this->m_puppetRawPositions[index + 1] * this->m_lastScale.y);
	positions.push_back (this->m_puppetRawPositions[index + 2] * this->m_lastScale.z);
    }

    if (this->m_puppetSpacePosition == GL_NONE) {
	glGenBuffers (1, &this->m_puppetSpacePosition);
    }
    glBindBuffer (GL_ARRAY_BUFFER, this->m_puppetSpacePosition);
    glBufferData (GL_ARRAY_BUFFER, positions.size () * sizeof (GLfloat), positions.data (), GL_DYNAMIC_DRAW);
}

void CImage::setupPuppetGeometryCallback (Effects::CPass* pass) const {
    pass->setGeometryCallback (
	[this, pass] () {
	    const GLint position = glGetAttribLocation (pass->getProgramID (), "a_Position");
	    const GLint texCoord = glGetAttribLocation (pass->getProgramID (), "a_TexCoord");

	    if (position >= 0) {
		glEnableVertexAttribArray (position);
		glBindBuffer (GL_ARRAY_BUFFER, this->m_puppetSpacePosition);
		glVertexAttribPointer (position, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
	    }

	    if (texCoord >= 0) {
		glEnableVertexAttribArray (texCoord);
		glBindBuffer (GL_ARRAY_BUFFER, this->m_puppetTexCoord);
		glVertexAttribPointer (texCoord, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
	    }
	},
	[this] () {
	    GLint currentFramebuffer = 0;
	    glGetIntegerv (GL_DRAW_FRAMEBUFFER_BINDING, &currentFramebuffer);
	    if (currentFramebuffer != static_cast<GLint> (this->getScene ().getFBO ()->getFramebuffer ())) {
		GLfloat previousClearColor[4] = {};
		glGetFloatv (GL_COLOR_CLEAR_VALUE, previousClearColor);
		glClearColor (0.0f, 0.0f, 0.0f, 0.0f);
		glClear (GL_COLOR_BUFFER_BIT);
		glClearColor (
		    previousClearColor[0], previousClearColor[1], previousClearColor[2], previousClearColor[3]
		);
	    }
	    glEnable (GL_DEPTH_CLAMP);
	    glDisable (GL_CULL_FACE);
	    glBindBuffer (GL_ELEMENT_ARRAY_BUFFER, this->m_puppetIndices);
	    glDrawElements (GL_TRIANGLES, this->m_puppetIndexCount, GL_UNSIGNED_SHORT, nullptr);
	    glDisable (GL_DEPTH_CLAMP);
	},
	[pass] () {
	    const GLint position = glGetAttribLocation (pass->getProgramID (), "a_Position");
	    const GLint texCoord = glGetAttribLocation (pass->getProgramID (), "a_TexCoord");

	    if (position >= 0) {
		glDisableVertexAttribArray (position);
	    }

	    if (texCoord >= 0) {
		glDisableVertexAttribArray (texCoord);
	    }
	}
    );
}

void CImage::setup () {
    // do not double-init stuff, that's bad!
    if (this->m_initialized) {
	return;
    }

    // TODO: CHECK ORDER OF THINGS, 2419444134'S ID 27 DEPENDS ON 104'S COMPOSITE_A WHEN OUR LAST RENDER IS ON
    // COMPOSITE_B
    // TODO: SUPPORT PASSTHROUGH (IT'S A SHADER)
    if (this->m_image.model->passthrough) {
	// passthrough images without effects are bad, do not draw them
	if (this->m_image.effects.empty ()) {
	    return;
	}

	// Some have attempted to declare effects with visible set to false.
	bool allEffectsInvisible = true;
	for (const auto& cur : this->m_image.effects) {
	    if (cur->visible->value->getBool ()) {
		allEffectsInvisible = false;
		break;
	    }
	}

	if (allEffectsInvisible) {
	    return;
	}
    }

    const auto& debug = this->getScene ().getContext ().getApp ().getContext ().settings.render.debug;

    this->updateColor4 ();

    // copy pass to the composite layer
    for (const auto& cur : this->getImage ().model->material->passes) {
	this->m_passes.push_back (
	    new CPass (*this, std::make_shared<FBOProvider> (this), *cur, std::nullopt, std::nullopt, std::nullopt)
	);
    }

    // prepare the passes list
    if (!debug.baseOnly && !this->getImage ().effects.empty ()) {
	// generate the effects used by this material
	for (const auto& cur : this->m_image.effects) {
	    if (std::find (debug.skipEffects.begin (), debug.skipEffects.end (), static_cast<int> (cur->id))
		!= debug.skipEffects.end ()) {
		continue;
	    }

	    // do not add non-visible effects, this might need some adjustements tho as some effects might not be
	    // visible but affect the output of the image...
	    if (!cur->visible->value->getBool ()) {
		continue;
	    }

	    const auto fboProvider = std::make_shared<FBOProvider> (this);

	    // create all the fbos for this effect
	    for (const auto& fbo : cur->effect->fbos) {
		fboProvider->create (*fbo, this->m_texture->getFlags (), this->getSize ());
	    }

	    // TODO: MAKE USE OF ZIP OPERATOR IN BOOST? WAY OVERKILL JUST FOR THIS...

	    auto curEffect = cur->effect->passes.begin ();
	    auto endEffect = cur->effect->passes.end ();
	    auto curOverride = cur->passOverrides.begin ();
	    auto endOverride = cur->passOverrides.end ();

	    for (; curEffect != endEffect; ++curEffect) {
		if (!(*curEffect)->material.has_value ()) {
		    if (!(*curEffect)->command.has_value ()) {
			sLog.error ("Pass without material and command not supported");
			continue;
		    }

		    if (!(*curEffect)->source.has_value ()) {
			sLog.error ("Pass without material and source not supported");
			continue;
		    }

		    if (!(*curEffect)->target.has_value ()) {
			sLog.error ("Pass without material and target not supported");
			continue;
		    }

		    if ((*curEffect)->command != Command_Copy) {
			sLog.error ("Only copy command is supported for pass without material");
			continue;
		    }

		    auto virtualPass
			= std::make_unique<MaterialPass> (MaterialPass { .blending = BlendingMode_Normal,
									 .cullmode = CullingMode_Disable,
									 .depthtest = DepthtestMode_Disabled,
									 .depthwrite = DepthwriteMode_Disabled,
									 .shader = "commands/copy",
									 .textures = { { 0, *(*curEffect)->source } },
									 .combos = {},
									 .constants = {} });

		    const auto& config = *this->m_virtualPassess.emplace_back (std::move (virtualPass));

		    // build a pass for a copy shader
		    this->m_passes.push_back (new CPass (
			*this, fboProvider, config, std::nullopt, std::nullopt, (*curEffect)->target.value ()
		    ));
		} else {
		    for (auto& pass : (*curEffect)->material.value ()->passes) {
			const auto override = curOverride != endOverride
			    ? **curOverride
			    : std::optional<std::reference_wrapper<const ImageEffectPassOverride>> (std::nullopt);
			const auto target = (*curEffect)->target.has_value ()
			    ? *(*curEffect)->target
			    : std::optional<std::reference_wrapper<std::string>> (std::nullopt);

			this->m_passes.push_back (
			    new CPass (*this, fboProvider, *pass, override, (*curEffect)->binds, target)
			);
		    }

		    if (curOverride != endOverride) {
			++curOverride;
		    }
		}
	    }
	}
    }

    if (!debug.baseOnly) {
	const auto magentaCompositeTint = findMagentaCompositeTint (this->m_image, debug.skipEffects);
	if (magentaCompositeTint.has_value ()) {
	    auto tintOverride = std::make_unique<ImageEffectPassOverride> (ImageEffectPassOverride {
		.id = -1,
		.combos = {
		    { "BLENDMODE", 30 },
		},
		.constants = {},
		.textures = {},
	    });
	    tintOverride->constants.emplace ("color", UserSettingBuilder::fromValue (magentaCompositeTint.value ()));
	    tintOverride->constants.emplace ("alpha", UserSettingBuilder::fromValue (1.0f));

	    this->m_materials.compatibilityMaterials.emplace_back (
		MaterialParser::load (this->getScene ().getScene ().project, "materials/effects/tint.json")
	    );
	    this->m_materials.compatibilityOverrides.emplace_back (std::move (tintOverride));

	    this->m_passes.push_back (new CPass (
		*this, std::make_shared<FBOProvider> (this),
		**this->m_materials.compatibilityMaterials.back ()->passes.begin (),
		*this->m_materials.compatibilityOverrides.back (), std::nullopt, std::nullopt
	    ));
	}
    }

    // extra render pass if there's any blending to be done
    if (!debug.baseOnly && this->m_image.colorBlendMode->value->getInt () > 0) {
	this->m_materials.colorBlending.material
	    = MaterialParser::load (this->getScene ().getScene ().project, "materials/util/effectpassthrough.json");
	this->m_materials.colorBlending.override = std::make_unique<ImageEffectPassOverride> (ImageEffectPassOverride {
            .id = -1,
            .combos = {
                {"BLENDMODE", this->m_image.colorBlendMode->value->getInt()},
            },
            .constants = {},
            .textures = {},
        });

	this->m_passes.push_back (new CPass (
	    *this, std::make_shared<FBOProvider> (this), **this->m_materials.colorBlending.material->passes.begin (),
	    *this->m_materials.colorBlending.override, std::nullopt, std::nullopt
	));
    }

    // When a puppet mesh has effects, run all effects on the flat source texture first
    // and append a final pass that warps the post-effect FBO onto the skinned puppet mesh.
    if (this->m_hasPuppetMesh && this->m_passes.size () > 1 && !this->getImage ().model->material->passes.empty ()) {
	const auto& srcPass = **this->getImage ().model->material->passes.begin ();
	auto virtualPass = std::make_unique<MaterialPass> (MaterialPass {
	    .blending = srcPass.blending,
	    .cullmode = CullingMode_Disable,
	    .depthtest = srcPass.depthtest,
	    .depthwrite = srcPass.depthwrite,
	    .shader = "genericimage2",
	    .textures = {},
	    .usertextures = {},
	    .combos = {},
	    .constants = {},
	});
	virtualPass->constants.emplace ("Brightness", UserSettingBuilder::fromValue (1.0f));
	virtualPass->constants.emplace ("Alpha", UserSettingBuilder::fromValue (1.0f));
	const auto& config = *this->m_virtualPassess.emplace_back (std::move (virtualPass));
	this->m_passes.push_back (
	    new CPass (*this, std::make_shared<FBOProvider> (this), config, std::nullopt, std::nullopt, std::nullopt)
	);
    }

    // if there's more than one pass the blendmode has to be moved from the beginning to the end
    if (this->m_passes.size () > 1) {
	const auto first = this->m_passes.begin ();
	const auto last = this->m_passes.rbegin ();

	(*last)->setBlendingMode ((*first)->getBlendingMode ());
	(*first)->setBlendingMode (BlendingMode_Normal);
    }

    CRenderable::setup ();

    this->setupPasses ();
    this->m_initialized = true;
}

void CImage::setupPasses () {
    // do a pass on everything and setup proper inputs and values
    std::shared_ptr<const CFBO> drawTo = this->m_currentMainFBO;
    std::shared_ptr<const TextureProvider> asInput = this->getTexture ();
    GLuint texcoord = this->getTexCoordCopy ();

    auto cur = this->m_passes.begin ();
    auto end = this->m_passes.end ();
    bool first = true;
    bool inTargetEffectSequence = false;
    std::shared_ptr<const TextureProvider> effectInput = nullptr;

    for (; cur != end; ++cur) {
	// TODO: PROPERLY CHECK EFFECT'S VISIBILITY AND TAKE IT INTO ACCOUNT
	// TODO: THIS REQUIRES ON-THE-FLY EVALUATION OF EFFECTS VISIBILITY TO FIGURE OUT
	// TODO: WHICH ONE IS THE LAST + A FEW OTHER THINGS
	Effects::CPass* pass = *cur;
	std::shared_ptr<const CFBO> prevDrawTo = drawTo;
	bool writesToTarget = false;
	const bool isFirstPass = first;
	GLuint spacePosition = (isFirstPass) ? this->getCopySpacePosition () : this->getPassSpacePosition ();
	const glm::mat4* projection
	    = (isFirstPass) ? &this->m_modelViewProjectionCopy : &this->m_modelViewProjectionPass;
	const glm::mat4* inverseProjection
	    = (isFirstPass) ? &this->m_modelViewProjectionCopyInverse : &this->m_modelViewProjectionPassInverse;
	first = false;

	pass->setModelMatrix (isFirstPass ? &this->m_copyWorldModelMatrix : &this->m_modelMatrix);
	pass->setViewProjectionMatrix (
	    isFirstPass ? &this->m_copyWorldViewProjectionMatrix : &this->m_viewProjectionMatrix
	);

	writesToTarget = this->configurePassTarget (pass, drawTo, asInput, effectInput, inTargetEffectSequence);
	// determine if it's the last element in the list as this is a screen-copy-like process
	// TODO: PROPERLY CHECK IF THIS IS ALL THAT'S NEEDED
	if (!writesToTarget && this->shouldRenderFinalPass (std::next (cur) == end)) {
	    // TODO: PROPERLY CHECK EFFECT'S VISIBILITY AND TAKE IT INTO ACCOUNT
	    spacePosition = this->m_hasPuppetMesh ? this->m_puppetSpacePosition : this->getSceneSpacePosition ();
	    drawTo = this->getScene ().getFBO ();
	    projection = &this->m_modelViewProjectionScreen;
	    inverseProjection = &this->m_modelViewProjectionScreenInverse;
	    pass->setModelMatrix (&this->m_identityMatrix);
	    pass->setViewProjectionMatrix (&this->m_modelViewProjectionScreen);
	    if (this->m_hasPuppetMesh) {
		this->setupPuppetGeometryCallback (pass);
	    }
	}

	pass->setDestination (drawTo);
	pass->setInput (asInput);
	pass->setPreviousInput (inTargetEffectSequence ? effectInput : nullptr);
	pass->setPosition (spacePosition);
	pass->setTexCoord (texcoord);
	pass->setModelViewProjectionMatrix (projection);
	pass->setModelViewProjectionMatrixInverse (inverseProjection);

	texcoord = this->getTexCoordPass ();

	if (writesToTarget) {
	    asInput = drawTo;
	    drawTo = prevDrawTo;
	} else {
	    drawTo = prevDrawTo;
	    this->pinpongFramebuffer (&drawTo, &asInput);
	    inTargetEffectSequence = false;
	    effectInput = nullptr;
	}
    }
}

bool CImage::shouldRenderFinalPass (bool isLastPass) const {
    if (!isLastPass || !this->getImage ().visible->value->getBool ()) {
	return false;
    }

    const auto& debug = this->getScene ().getContext ().getApp ().getContext ().settings.render.debug;
    return !(debug.noSolidFinal && this->getImage ().model->solidlayer);
}

bool CImage::configurePassTarget (
    Effects::CPass* pass, std::shared_ptr<const CFBO>& drawTo, const std::shared_ptr<const TextureProvider>& asInput,
    std::shared_ptr<const TextureProvider>& effectInput, bool& inTargetEffectSequence
) {
    if (!pass->getTarget ().has_value ()) {
	return false;
    }

    const std::string target = pass->getTarget ().value ();
    std::shared_ptr<const CFBO> resolved = pass->getFBOProvider ()->find (target);
    if (resolved == nullptr) {
	resolved = this->getScene ().findFBO (target);
    }
    if (resolved == nullptr) {
	sLog.error (
	    "Pass target FBO '", target, "' could not be resolved for object ", pass->getRenderable ().getId (),
	    " shader=", pass->getPass ().shader
	);
	return false;
    }

    if (!inTargetEffectSequence) {
	effectInput = asInput;
	inTargetEffectSequence = true;
    }
    drawTo = resolved;
    return true;
}

void CImage::pinpongFramebuffer (std::shared_ptr<const CFBO>* drawTo, std::shared_ptr<const TextureProvider>* asInput) {
    // temporarily store FBOs used
    std::shared_ptr<const CFBO> currentMainFBO = this->m_currentMainFBO;
    std::shared_ptr<const CFBO> currentSubFBO = this->m_currentSubFBO;

    if (drawTo != nullptr) {
	*drawTo = currentSubFBO;
    }
    if (asInput != nullptr) {
	*asInput = currentMainFBO;
    }

    // swap the FBOs
    this->m_currentMainFBO = currentSubFBO;
    this->m_currentSubFBO = currentMainFBO;
}

bool CImage::isEffectivelyVisible () const {
    constexpr int kMaxParentDepth = 32;
    const Object* current = &this->getImage ();
    for (int depth = 0; depth <= kMaxParentDepth; ++depth) {
	if (current->is<Image> ()) {
	    if (!current->as<Image> ()->visible->value->getBool ()) {
		return false;
	    }
	} else if (current->is<Text> ()) {
	    if (!current->as<Text> ()->visible->value->getBool ()) {
		return false;
	    }
	} else if (!current->groupVisible->value->getBool ()) {
	    return false;
	}

	if (!current->parent.has_value ()) {
	    return true;
	}

	const auto* parentObject = this->getScene ().getObject (current->parent.value ());
	if (parentObject == nullptr) {
	    return true;
	}
	current = &parentObject->getObject ();
    }
    return true;
}

void CImage::render () {
    // do not try to render something that did not initialize successfully
    if (!this->m_initialized) {
	return;
    }

    if (!this->isEffectivelyVisible ()) {
	return;
    }

    this->updateColor4 ();

    glColorMask (true, true, true, true);

    // Always update screen transform (handles rotation + parallax dynamically)
    this->updateScreenSpacePosition ();
    if (this->m_hasPuppetMesh) {
	if (!this->m_puppetBones.empty ()) {
	    this->updatePuppetAnimation (this->m_size);
	} else {
	    this->updatePuppetPositionBuffer (this->m_size);
	}
    }

#if !NDEBUG
    std::string str = "Image ";

    if (this->getScene ().getScene ().camera.bloom.enabled->value->getBool () && this->getId () == -1) {
	str += "bloom";
    } else {
	str += this->getImage ().name + " (" + std::to_string (this->getId ()) + ", "
	    + this->getImage ().model->material->filename + ")";
    }

    glPushDebugGroup (GL_DEBUG_SOURCE_APPLICATION, 0, -1, str.c_str ());
#endif /* DEBUG */

    auto cur = this->m_passes.begin ();

    for (const auto end = this->m_passes.end (); cur != end; ++cur) {
	if (std::next (cur) == end) {
	    glColorMask (true, true, true, false);
	}

	(*cur)->render ();
    }

#if !NDEBUG
    glPopDebugGroup ();
#endif /* DEBUG */
}

const float& CImage::getBrightness () const { return this->m_image.brightness->value->getFloat (); }

const float& CImage::getUserAlpha () const { return this->m_image.alpha->value->getFloat (); }

const float& CImage::getAlpha () const { return this->m_image.alpha->value->getFloat (); }

const glm::vec3& CImage::getColor () const { return this->m_image.color->value->getVec3 (); }

void CImage::updateColor4 () {
    const glm::vec4& color = this->m_image.color->value->getVec4 ();
    const float brightness = this->m_image.brightness->value->getFloat ();
    const float alpha = this->m_image.alpha->value->getFloat ();
    this->m_color4 = glm::vec4 (color.r * brightness, color.g * brightness, color.b * brightness, color.a * alpha);
}

const glm::vec4& CImage::getColor4 () const { return this->m_color4; }

const glm::vec3& CImage::getCompositeColor () const { return this->m_image.color->value->getVec3 (); }

glm::vec2 CImage::resolveGeometrySize (float sceneWidth, float sceneHeight, glm::vec3& origin) const {
    glm::vec2 size = this->getSize ();

    if ((size.x == 0.0f || size.y == 0.0f) && this->m_texture != nullptr) {
	size.x = static_cast<float> (this->m_texture->getRealWidth ());
	size.y = static_cast<float> (this->m_texture->getRealHeight ());
    } else if (
	(size.x == 0.0f || size.y == 0.0f) && this->getImage ().model->width.has_value ()
	&& this->getImage ().model->height.has_value ()
    ) {
	size.x = static_cast<float> (this->getImage ().model->width.value ());
	size.y = static_cast<float> (this->getImage ().model->height.value ());
    }

    if (this->getImage ().model->fullscreen) {
	size = { sceneWidth, sceneHeight };
	origin = { sceneWidth / 2.0f, sceneHeight / 2.0f, 0.0f };
    }

    return size;
}

void CImage::updateScenePosition (
    const glm::vec3& origin, const glm::vec2& size, const glm::vec3& scale, float sceneWidth, float sceneHeight
) {
    const glm::vec2 scaledSize = size * glm::vec2 (scale);
    this->m_pos.x = origin.x - (scaledSize.x / 2.0f);
    this->m_pos.w = origin.y + (scaledSize.y / 2.0f);
    this->m_pos.z = origin.x + (scaledSize.x / 2.0f);
    this->m_pos.y = origin.y - (scaledSize.y / 2.0f);

    if (this->getImage ().alignment.find ("top") != std::string::npos) {
	this->m_pos.y -= scaledSize.y / 2.0f;
	this->m_pos.w -= scaledSize.y / 2.0f;
    } else if (this->getImage ().alignment.find ("bottom") != std::string::npos) {
	this->m_pos.y += scaledSize.y / 2.0f;
	this->m_pos.w += scaledSize.y / 2.0f;
    }

    if (this->getImage ().alignment.find ("left") != std::string::npos) {
	this->m_pos.x += scaledSize.x / 2.0f;
	this->m_pos.z += scaledSize.x / 2.0f;
    } else if (this->getImage ().alignment.find ("right") != std::string::npos) {
	this->m_pos.x -= scaledSize.x / 2.0f;
	this->m_pos.z -= scaledSize.x / 2.0f;
    }

    this->m_pos.x -= sceneWidth / 2.0f;
    this->m_pos.y = sceneHeight / 2.0f - this->m_pos.y;
    this->m_pos.z -= sceneWidth / 2.0f;
    this->m_pos.w = sceneHeight / 2.0f - this->m_pos.w;
}

void CImage::uploadGeometryBuffers (const glm::vec2& size) {
    GLfloat sceneSpacePosition[] = { this->m_pos.x, this->m_pos.y, 0.0f, this->m_pos.x, this->m_pos.w, 0.0f,
				     this->m_pos.z, this->m_pos.y, 0.0f, this->m_pos.z, this->m_pos.y, 0.0f,
				     this->m_pos.x, this->m_pos.w, 0.0f, this->m_pos.z, this->m_pos.w, 0.0f };

    float width = 1.0f;
    float height = 1.0f;
    if (this->getTexture () != nullptr && !this->getTexture ()->isAnimated ()
	&& (this->getTexture ()->getTextureWidth (0) != this->getTexture ()->getRealWidth ()
	    || this->getTexture ()->getTextureHeight (0) != this->getTexture ()->getRealHeight ())) {
	width = static_cast<float> (this->getTexture ()->getRealWidth ())
	    / static_cast<float> (this->getTexture ()->getTextureWidth (0));
	height = static_cast<float> (this->getTexture ()->getRealHeight ())
	    / static_cast<float> (this->getTexture ()->getTextureHeight (0));
    }

    float x = 0.0f;
    float y = 0.0f;
    GLfloat realWidth = size.x;
    GLfloat realHeight = size.y;
    GLfloat realX = 0.0f;
    GLfloat realY = 0.0f;

    if (this->getImage ().model->passthrough) {
	width = 1.0f;
	height = 1.0f;
	realX = this->m_pos.x;
	realY = this->m_pos.w;
	realWidth = this->m_pos.z;
	realHeight = this->m_pos.y;

	if (this->getImage ().model->fullscreen) {
	    realX = -1.0f;
	    realY = -1.0f;
	    realWidth = 1.0f;
	    realHeight = 1.0f;
	}
    }

    GLfloat texcoordCopy[] = { x, height, x, y, width, height, width, height, x, y, width, y };
    GLfloat copySpacePosition[] = { realX,     realHeight, 0.0f, realX, realY, 0.0f, realWidth, realHeight, 0.0f,
				    realWidth, realHeight, 0.0f, realX, realY, 0.0f, realWidth, realY,      0.0f };

    glBindBuffer (GL_ARRAY_BUFFER, this->m_sceneSpacePosition);
    glBufferData (GL_ARRAY_BUFFER, sizeof (sceneSpacePosition), sceneSpacePosition, GL_DYNAMIC_DRAW);
    glBindBuffer (GL_ARRAY_BUFFER, this->m_copySpacePosition);
    glBufferData (GL_ARRAY_BUFFER, sizeof (copySpacePosition), copySpacePosition, GL_DYNAMIC_DRAW);
    glBindBuffer (GL_ARRAY_BUFFER, this->m_texcoordCopy);
    glBufferData (GL_ARRAY_BUFFER, sizeof (texcoordCopy), texcoordCopy, GL_DYNAMIC_DRAW);

    this->m_sceneCenter
	= glm::vec3 ((this->m_pos.x + this->m_pos.z) / 2.0f, (this->m_pos.y + this->m_pos.w) / 2.0f, 0.0f);
    this->m_modelViewProjectionCopy = this->getImage ().model->passthrough
	? this->m_modelViewProjectionScreen
	: glm::ortho<float> (0.0, size.x, 0.0, size.y);
    this->m_modelViewProjectionCopyInverse = glm::inverse (this->m_modelViewProjectionCopy);
    this->m_modelMatrix = glm::ortho<float> (0.0, size.x, 0.0, size.y);
    if (!this->getImage ().model->passthrough && size.x > 0.0f && size.y > 0.0f
	&& std::abs (this->m_pos.z - this->m_pos.x) > 1e-4f && std::abs (this->m_pos.y - this->m_pos.w) > 1e-4f) {
	glm::mat4 copyToWorld (1.0f);
	copyToWorld = glm::translate (copyToWorld, glm::vec3 (this->m_pos.x, this->m_pos.w, 0.0f));
	copyToWorld = glm::scale (
	    copyToWorld,
	    glm::vec3 ((this->m_pos.z - this->m_pos.x) / size.x, (this->m_pos.y - this->m_pos.w) / size.y, 1.0f)
	);
	this->m_copyWorldModelMatrix = copyToWorld;
	this->m_copyWorldViewProjectionMatrix = this->m_modelViewProjectionCopy * glm::inverse (copyToWorld);
    } else {
	this->m_copyWorldModelMatrix = this->m_modelMatrix;
	this->m_copyWorldViewProjectionMatrix = this->m_viewProjectionMatrix;
    }
}

void CImage::applyParallaxOrigin (glm::vec3& origin, float sceneWidth, float sceneHeight) const {
    if (!this->getScene ().getScene ().camera.parallax.enabled->value->getBool ()
	|| this->getImage ().model->fullscreen) {
	return;
    }

    const float parallaxAmount = this->getScene ().getScene ().camera.parallax.amount->value->getFloat ();
    const glm::vec2 depth = this->getImage ().parallaxDepth->value->getVec2 ();
    const float halfW = sceneWidth / 2.0f;
    const float halfH = sceneHeight / 2.0f;

    origin.x = halfW + (origin.x - halfW) * (1.0f + depth.x * parallaxAmount);
    origin.y = halfH + (origin.y - halfH) * (1.0f + depth.y * parallaxAmount);
}

CImage::ResolvedTransform CImage::updateGeometryBuffers () {
    auto sceneWidth = static_cast<float> (this->getScene ().getWidth ());
    auto sceneHeight = static_cast<float> (this->getScene ().getHeight ());
    const auto transform = this->resolveTransform (this->getImage ());
    glm::vec3 origin = transform.origin;
    const glm::vec3 scale = transform.scale;
    const glm::vec2 size = this->resolveGeometrySize (sceneWidth, sceneHeight, origin);
    this->m_size = size;
    this->m_lastScale = scale;

    this->applyParallaxOrigin (origin, sceneWidth, sceneHeight);
    this->updateScenePosition (origin, size, scale, sceneWidth, sceneHeight);
    this->uploadGeometryBuffers (size);
    return transform;
}

void CImage::updateScreenSpacePosition () {
    const ResolvedTransform transform = this->updateGeometryBuffers ();

    // Build rotation from angles (already in radians from scene.json — see CParticle.cpp:2119)
    // Negate X and Z rotations to account for Y-flipped coordinate system (CParticle.cpp:2120)
    const float angle = transform.angle;
    glm::mat4 rotModel = glm::mat4 (1.0f);
    if (angle != 0.0f) {
	rotModel = glm::translate (rotModel, this->m_sceneCenter);
	rotModel = glm::rotate (rotModel, -angle, glm::vec3 (0.0f, 0.0f, 1.0f));
	rotModel = glm::translate (rotModel, -this->m_sceneCenter);
    }

    glm::mat4 mvp
	= this->getScene ().getCamera ().getProjection () * this->getScene ().getCamera ().getLookAt () * rotModel;

    // Apply parallax displacement if enabled
    if (this->getScene ().getScene ().camera.parallax.enabled->value->getBool ()
	&& !this->getScene ().getContext ().getApp ().getContext ().settings.mouse.disableparallax) {
	const glm::vec2 depth = this->getImage ().parallaxDepth->value->getVec2 ();
	const glm::vec2* displacement = this->getScene ().getParallaxDisplacement ();
	const float sceneWidth = static_cast<float> (this->getScene ().getWidth ());
	const float sceneHeight = static_cast<float> (this->getScene ().getHeight ());
	const float x = depth.x * displacement->x * sceneWidth;
	const float y = depth.y * displacement->y * sceneHeight;
	mvp = glm::translate (mvp, { x, y, 0.0f });
    }

    this->m_modelViewProjectionScreen = mvp;
    this->m_modelViewProjectionScreenInverse = glm::inverse (mvp);
    if (this->getImage ().model->passthrough) {
	this->m_modelViewProjectionCopy = this->m_modelViewProjectionScreen;
	this->m_modelViewProjectionCopyInverse = this->m_modelViewProjectionScreenInverse;
    }
}

const Image& CImage::getImage () const { return this->m_image; }

glm::vec2 CImage::getSize () const {
    if (this->m_size.x > 0.0f && this->m_size.y > 0.0f) {
	return this->m_size;
    }
    if (this->m_texture == nullptr) {
	return this->getImage ().size;
    }

    return { this->m_texture->getRealWidth (), this->m_texture->getRealHeight () };
}

GLuint CImage::getSceneSpacePosition () const { return this->m_sceneSpacePosition; }

GLuint CImage::getCopySpacePosition () const { return this->m_copySpacePosition; }

GLuint CImage::getPassSpacePosition () const { return this->m_passSpacePosition; }

GLuint CImage::getTexCoordCopy () const { return this->m_texcoordCopy; }

GLuint CImage::getTexCoordPass () const { return this->m_texcoordPass; }
