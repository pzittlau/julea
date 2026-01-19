/*
 * JULEA - Flexible storage framework
 * Copyright (C) 2017 Olga Perevalova
 * Copyright (C) 2017 Eugen Betke
 * Copyright (C) 2018-2019 Johannes Coym
 * Copyright (C) 2019-2024 Michael Kuhn
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

/**
 * \file
 **/

/// \todo check whether version is up to date: https://github.com/Olgasnezh/hdf5-vol-sqlite-plugin
/// \todo clean up
/// \todo fix memory leaks

/// \todo
#define H5Sencode_vers 1

#include <julea-config.h>

#include <glib.h>

#include <bson.h>

#include <hdf5.h>
#include <H5PLextern.h>

#include <string.h>

#include <hdf5/jhdf5.h>

#include <julea.h>
#include <julea-kv.h>
#include <julea-object.h>

#include "jhdf5-bson.h"

#define _GNU_SOURCE

#define JULEA 520

#define J_HDF5_BACKEND "hdf5"

#define H5VL_JULEA_KV_CAP_FLAGS \
	(H5VL_CAP_FLAG_ATTR_BASIC | H5VL_CAP_FLAG_DATASET_BASIC | H5VL_CAP_FLAG_FILE_BASIC | H5VL_CAP_FLAG_GROUP_BASIC | H5VL_CAP_FLAG_LINK_BASIC | H5VL_CAP_FLAG_OBJECT_BASIC | H5VL_CAP_FLAG_STORAGE_SIZE)

typedef struct JHDF5Object JHDF5Object;

struct JHDF5Object
{
	enum JHDF5Type type;
	char* path; /* Full path / KV key location */
	char* name; /* Relative name */
	JKV* kv;    /* Metadata KV */

	union
	{
		/* Dataset specific */
		struct
		{
			size_t data_size;
			JDistribution* distribution;
			JDistributedObject* object;
		} dataset;

		/* Attribute specific */
		struct
		{
			size_t data_size;
			JKV* ts; /* Type/Space KV */
		} attr;
	};
};

struct JHDF5IndexRange
{
	guint64 start;
	guint64 stop; /* inclusive */
};

typedef struct JHDF5IndexRange JHDF5IndexRange;

static JSemantics* j_hdf5_semantics;

static void
j_hdf5_space_to_range_points(hid_t mem_space_id, gint stored_ndims, hsize_t* stored_dims, GArray* range_arr)
{
	hssize_t npoints = H5Sget_select_elem_npoints(mem_space_id);
	g_autofree hsize_t* point_current_arr = g_new(hsize_t, MAX(1, (guint)stored_ndims));
	JHDF5IndexRange range = { 0, 0 };
	gboolean range_valid = FALSE;

	if (npoints <= 0)
		return;

	for (hssize_t i = 0; i < npoints; i++)
	{
		hssize_t point_current;
		guint skipsize;

		if (H5Sget_select_elem_pointlist(mem_space_id, (hsize_t)i, 1, point_current_arr) < 0)
			return;

		point_current = (hssize_t)point_current_arr[stored_ndims - 1];
		skipsize = (guint)stored_dims[stored_ndims - 1];

		for (gint j = 2; j <= stored_ndims; j++)
		{
			point_current += (hssize_t)point_current_arr[stored_ndims - j] * skipsize;
			skipsize *= (guint)stored_dims[stored_ndims - j];
		}

		if (range_valid)
		{
			if ((guint64)point_current == range.stop + 1)
			{
				range.stop++;
			}
			else
			{
				g_array_append_val(range_arr, range);
				range.start = (guint64)point_current;
				range.stop = (guint64)point_current;
			}
		}
		else
		{
			range.start = (guint64)point_current;
			range.stop = (guint64)point_current;
			range_valid = TRUE;
		}
	}

	if (range_valid)
	{
		g_array_append_val(range_arr, range);
	}
}

static void
j_hdf5_space_to_range_hyperslabs(hid_t mem_space_id, gint stored_ndims, hsize_t* stored_dims, GArray* range_arr)
{
	hssize_t hyperslab_count;
	hssize_t hyperslab_index;
	gint i;
	gint current_counter;
	gboolean found;
	gboolean first;
	JHDF5IndexRange range = { 0, 0 };
	JHDF5IndexRange range_tmp;
	gboolean range_valid = FALSE;
	g_autofree hsize_t* hyperslab_coordinates = NULL;
	g_autofree hsize_t* hyperslab_counters = NULL;
	g_autofree hsize_t* hyperslab_skip_size = NULL;

	if ((hyperslab_count = H5Sget_select_hyper_nblocks(mem_space_id)) < 0)
	{
		return;
	}

	hyperslab_coordinates = g_new(hsize_t, stored_ndims * 2);
	hyperslab_counters = g_new(hsize_t, stored_ndims);
	hyperslab_skip_size = g_new(hsize_t, stored_ndims > 0 ? stored_ndims : 1);

	hyperslab_skip_size[stored_ndims - 1] = 1;
	for (i = stored_ndims - 1; i > 0; i--)
	{
		hyperslab_skip_size[i - 1] = hyperslab_skip_size[i] * stored_dims[i];
	}

	for (hyperslab_index = 0; hyperslab_index < hyperslab_count; hyperslab_index++)
	{
		if (H5Sget_select_hyper_blocklist(mem_space_id, hyperslab_index, 1, hyperslab_coordinates) < 0)
		{
			return;
		}

		for (i = 0; i < stored_ndims; i++)
		{
			hyperslab_counters[i] = hyperslab_coordinates[i];
		}

		current_counter = stored_ndims - 1;
		first = TRUE;

		do
		{
			found = FALSE;
			while (current_counter >= 0)
			{
				if ((hyperslab_counters[current_counter] < hyperslab_coordinates[stored_ndims + current_counter]) || first)
				{
					found = TRUE;
					first = FALSE;
					break;
				}
				for (i = 0; i < stored_ndims; i++)
				{
					hyperslab_counters[current_counter] = hyperslab_coordinates[i];
				}
				current_counter--;
			}

			if (!found)
			{
				break;
			}

			range_tmp.start = 0;
			for (i = 0; i < stored_ndims; i++)
			{
				range_tmp.start += hyperslab_counters[i] * hyperslab_skip_size[i];
			}
			range_tmp.stop = range_tmp.start + hyperslab_coordinates[stored_ndims * 2 - 1] - hyperslab_coordinates[stored_ndims - 1];

			if (!range_valid)
			{
				range.start = range_tmp.start;
				range.stop = range_tmp.stop;
				range_valid = TRUE;
			}
			else
			{
				if (range.stop + 1 == range_tmp.start)
				{
					range.stop = range_tmp.stop;
				}
				else
				{
					g_array_append_val(range_arr, range);
					range.start = range_tmp.start;
					range.stop = range_tmp.stop;
				}
			}
			hyperslab_counters[current_counter]++;
		} while (1);
	}

	if (range_valid)
	{
		g_array_append_val(range_arr, range);
	}
}

static void
j_hdf5_space_to_range_all(hid_t mem_space_id, hid_t stored_space_id, GArray* range_arr)
{
	hssize_t npoints;
	JHDF5IndexRange range;

	if (mem_space_id == H5S_ALL)
	{
		npoints = H5Sget_simple_extent_npoints(stored_space_id);
	}
	else
	{
		npoints = H5Sget_simple_extent_npoints(mem_space_id);
	}

	if (npoints > 0)
	{
		range.start = 0;
		range.stop = npoints - 1;
		g_array_append_val(range_arr, range);
	}
}

static GArray*
j_hdf5_space_to_range(hid_t mem_space_id, hid_t stored_space_id)
{
	J_TRACE_FUNCTION(NULL);

	gint stored_ndims;
	GArray* range_arr;
	H5S_sel_type sel_type;
	g_autofree hsize_t* stored_dims = NULL;

	stored_ndims = H5Sget_simple_extent_ndims(stored_space_id);
	stored_dims = g_new(hsize_t, stored_ndims > 0 ? stored_ndims : 1);
	H5Sget_simple_extent_dims(stored_space_id, stored_dims, NULL);

	range_arr = g_array_new(FALSE, FALSE, sizeof(JHDF5IndexRange));
	sel_type = (mem_space_id == H5S_ALL) ? H5S_SEL_ALL : H5Sget_select_type(mem_space_id);

	switch (sel_type)
	{
		case H5S_SEL_POINTS:
			j_hdf5_space_to_range_points(mem_space_id, stored_ndims, stored_dims, range_arr);
			break;
		case H5S_SEL_HYPERSLABS:
			j_hdf5_space_to_range_hyperslabs(mem_space_id, stored_ndims, stored_dims, range_arr);
			break;
		case H5S_SEL_ALL:
			j_hdf5_space_to_range_all(mem_space_id, stored_space_id, range_arr);
			break;
		case H5S_SEL_NONE:
		case H5S_SEL_N:
		case H5S_SEL_ERROR:
		default:
			g_critical("%s NOT implemented or selection error !!", G_STRLOC);
			g_assert_not_reached();
	}

	return range_arr;
}

static gboolean
j_hdf5_kv_put_bson(JKV *kv, bson_t *bson)
{
	g_autoptr(JBatch) batch = j_batch_new(j_hdf5_semantics);
	guint32 len;
	gpointer value;

	value = bson_destroy_with_steal(bson, TRUE, &len);
	j_kv_put(kv, value, len, (GDestroyNotify)bson_free, batch);

	return j_batch_execute(batch);
}

/**
 * Returns the metadata key for Type and Space information.
 * "ts" stands for Type and Space.
 */
static char*
j_hdf5_get_ts_key(const char* path)
{
	return g_strconcat(path, "_ts", NULL);
}

/**
 * Returns the metadata key for Data information.
 */
static char*
j_hdf5_get_data_key(const char* path)
{
	return g_strconcat(path, "_data", NULL);
}

static gpointer
j_hdf5_get_kv_data(JKV* kv, guint32* len)
{
	g_autoptr(JBatch) batch = j_batch_new(j_hdf5_semantics);
	gpointer value = NULL;

	j_kv_get(kv, &value, len, batch);
	if (!j_batch_execute(batch))
	{
		g_free(value);
		return NULL;
	}
	return value;
}

/**
 * Helper to fetch KV data and initialize a static BSON object.
 * Returns TRUE on success, FALSE if KV not found or BSON invalid.
 */
static gboolean
j_hdf5_get_bson_metadata(JKV* kv, bson_t* b, gpointer* raw_ptr)
{
	guint32 len;
	*raw_ptr = j_hdf5_get_kv_data(kv, &len);
	if (!*raw_ptr) return FALSE;

	if (!bson_init_static(b, *raw_ptr, len))
	{
		g_free(*raw_ptr);
		*raw_ptr = NULL;
		return FALSE;
	}
	return TRUE;
}


/**
 * Internal helper to check if a KV key represents a valid child of a certain type.
 */
static gboolean
j_hdf5_is_valid_child_key(const char* key, const char* prefix, gboolean want_attr)
{
	const char* subpath = key + strlen(prefix);
	gboolean is_ts = g_str_has_suffix(key, "_ts");

	/* Nested paths are not direct children */
	if (strchr(subpath, '/')) return FALSE;
	/* Attributes always end in _ts in this backend */
	if (want_attr) return is_ts;
	/* Links/Groups/Datasets do NOT end in _ts */
	return !is_ts;
}


static hid_t
j_hdf5_get_dataset_space(JHDF5Object* d)
{
	g_autofree gpointer value = NULL;
	bson_t b;
	void* space_buf;
	hid_t sid;

	if (!j_hdf5_get_bson_metadata(d->kv, &b, &value))
		return H5I_INVALID_HID;

	space_buf = j_hdf5_deserialize_space(&b);
	if (!space_buf)
		return H5I_INVALID_HID;

	sid = H5Sdecode(space_buf);
	g_free(space_buf);

	return sid;
}

/**
 * Calculates the total storage size for a given type and space.
 */
static size_t
j_hdf5_calculate_storage_size(hid_t type_id, hid_t space_id)
{
	hssize_t npoints = H5Sget_simple_extent_npoints(space_id);
	size_t type_size = H5Tget_size(type_id);

	return (size_t)(npoints > 0 ? npoints : 1) * type_size;
}

static JHDF5Object*
j_hdf5_object_new(enum JHDF5Type type, char* path, char* name)
{
	JHDF5Object* obj = g_new0(JHDF5Object, 1);
	obj->type = type;
	obj->path = path;
	obj->name = name;
	if (path)
	{
		obj->kv = j_kv_new(J_HDF5_BACKEND, path);
	}
	return obj;
}

static void
j_hdf5_object_free(JHDF5Object* obj)
{
	if (!obj)
		return;

	if (obj->kv)
		j_kv_unref(obj->kv);

	g_free(obj->path);
	g_free(obj->name);

	switch (obj->type)
	{
		case J_HDF5_TYPE_DATASET:
			if (obj->dataset.distribution)
				j_distribution_unref(obj->dataset.distribution);
			if (obj->dataset.object)
				j_distributed_object_unref(obj->dataset.object);
			break;
		case J_HDF5_TYPE_ATTRIBUTE:
			if (obj->attr.ts)
				j_kv_unref(obj->attr.ts);
			break;
		case J_HDF5_TYPE_FILE:
		case J_HDF5_TYPE_GROUP:
		case J_HDF5_TYPE_LINK:
		case J_HDF5_TYPE_DATATYPE:
			break;
		default:
			break;
	}

	g_free(obj);
}

static char*
j_hdf5_resolve_path(void* obj, H5I_type_t type, const char* target)
{
	JHDF5Object* h_obj = (JHDF5Object*)obj;

	if (g_path_is_absolute(target))
	{
		const char* path_to_split = (type == H5I_FILE) ? h_obj->name : h_obj->path;
		char* first_slash = strchr(path_to_split + 1, '/');
		g_autofree char* file_root = first_slash ? g_strndup(path_to_split, first_slash - path_to_split) : g_strdup(path_to_split);

		return g_build_path("/", file_root, target, NULL);
	}

	return g_build_path("/", h_obj->path ? h_obj->path : h_obj->name, target, NULL);
}

static char*
j_hdf5_get_path_from_parent(void* parent_obj, H5I_type_t parent_type, const char* name)
{
	JHDF5Object* parent = (JHDF5Object*)parent_obj;
	const char* parent_path = NULL;

	switch (parent_type)
	{
		case H5I_FILE:
		case H5I_GROUP:
		case H5I_DATASET:
		case H5I_DATATYPE:
			parent_path = parent->path;
			break;
		case H5I_ATTR:
		case H5I_UNINIT:
		case H5I_BADID:
		case H5I_DATASPACE:
		case H5I_MAP:
		case H5I_VFL:
		case H5I_VOL:
		case H5I_GENPROP_CLS:
		case H5I_GENPROP_LST:
		case H5I_ERROR_CLASS:
		case H5I_ERROR_MSG:
		case H5I_ERROR_STACK:
		case H5I_SPACE_SEL_ITER:
		case H5I_EVENTSET:
		case H5I_NTYPES:
		default:
			return NULL;
	}

	if (!parent_path && parent->type == J_HDF5_TYPE_FILE)
	{
		parent_path = parent->name;
	}

	if (!parent_path)
		return NULL;

	return g_build_path("/", parent_path, name, NULL);
}

/**
 * Creates a new attribute
 *
 * \return attribute The new attribute
 **/
static void*
H5VL_julea_attr_create(void* obj, const H5VL_loc_params_t* loc_params, const char* attr_name, hid_t type_id, hid_t space_id, hid_t acpl_id, hid_t aapl_id, hid_t dxpl_id, void** req)
{
	J_TRACE_FUNCTION(NULL);

	JHDF5Object* attribute;
	char* location;
	g_autofree gchar* space_buf = NULL;
	g_autofree gchar* type_buf = NULL;
	gsize space_size;
	gsize type_size;
	g_autoptr(JBatch) batch = NULL;
	gchar* tsloc;

	(void)acpl_id;
	(void)aapl_id;
	(void)dxpl_id;
	(void)req;

	location = j_hdf5_get_path_from_parent(obj, loc_params->obj_type, attr_name);
	attribute = j_hdf5_object_new(J_HDF5_TYPE_ATTRIBUTE, location, g_strdup(attr_name));

	type_buf = j_hdf5_serialize_type(type_id, &type_size);
	space_buf = j_hdf5_serialize_space(space_id, &space_size);

    attribute->attr.data_size = j_hdf5_calculate_storage_size(type_id, space_id);

	tsloc = j_hdf5_get_ts_key(attribute->path);
	attribute->attr.ts = j_kv_new(J_HDF5_BACKEND, tsloc);
	g_free(tsloc);

	/* Write placeholder for main KV */
	batch = j_batch_new(j_hdf5_semantics);
	j_kv_put(attribute->kv, g_strdup(""), 1, g_free, batch);
	if (!j_batch_execute(batch))
	{
		return NULL;
	}

	/* Write Type/Space metadata */
	j_hdf5_kv_put_bson(attribute->attr.ts, j_hdf5_serialize_attribute(type_buf, type_size, space_buf, space_size));

	return attribute;
}

/**
 * Opens an attribute
 *
 * \return attribute The attribute
 **/
static void*
H5VL_julea_attr_open(void* obj, const H5VL_loc_params_t* loc_params, const char* attr_name, hid_t aapl_id, hid_t dxpl_id, void** req)
{
	J_TRACE_FUNCTION(NULL);
	g_autofree char* location = j_hdf5_get_path_from_parent(obj, loc_params->obj_type, attr_name);
	g_autofree char* tsloc = j_hdf5_get_ts_key(location);
	JHDF5Object* attribute = j_hdf5_object_new(J_HDF5_TYPE_ATTRIBUTE, g_steal_pointer(&location), g_strdup(attr_name));
	g_autofree gpointer ts_val = NULL;
	g_autofree gpointer data_val = NULL;
	bson_t b_ts, b_data;

	(void)aapl_id; (void)dxpl_id; (void)req;

	attribute->attr.ts = j_kv_new(J_HDF5_BACKEND, tsloc);
    
	if (!j_hdf5_get_bson_metadata(attribute->attr.ts, &b_ts, &ts_val))
	{
		j_hdf5_object_free(attribute);
		return NULL;
	}

	if (j_hdf5_get_bson_metadata(attribute->kv, &b_data, &data_val))
	{
		j_hdf5_deserialize_size(&b_data, &(attribute->attr.data_size));
	}

	return attribute;
}

/**
 * Reads the data from the attribute
 **/
static herr_t
H5VL_julea_attr_read(void* attr, hid_t dtype_id, void* buf, hid_t dxpl_id, void** req)
{
	J_TRACE_FUNCTION(NULL);

	JHDF5Object* attribute = attr;
    g_autofree gpointer value = NULL;
    bson_t b;

	(void)dtype_id;
	(void)dxpl_id;
	(void)req;

	if (j_hdf5_get_bson_metadata(attribute->kv, &b, &value))
	{
		j_hdf5_deserialize_attribute_data(&b, buf, attribute->attr.data_size);
	}

	return 1;
}

/**
 * Writes the data of the attribute
 **/
static herr_t
H5VL_julea_attr_write(void* attr, hid_t dtype_id, const void* buf, hid_t dxpl_id, void** req)
{
	J_TRACE_FUNCTION(NULL);

	JHDF5Object* attribute = attr;

	(void)dtype_id;
	(void)dxpl_id;
	(void)req;

	j_hdf5_kv_put_bson(attribute->kv, j_hdf5_serialize_attribute_data(buf, attribute->attr.data_size));

	return 1;
}

/**
 * Provides get Functions of the attribute
 *
 * \return ret_value The error code
 **/
static herr_t
H5VL_julea_attr_get(void* obj, H5VL_attr_get_args_t* args, hid_t dxpl_id, void** req)
{
	J_TRACE_FUNCTION(NULL);

	JHDF5Object* attribute = obj;
	herr_t ret_value = 0;
    g_autofree gpointer value = NULL;
    bson_t b;

	(void)dxpl_id;
	(void)req;

	switch (args->op_type)
	{
		case H5VL_ATTR_GET_ACPL:
			args->args.get_acpl.acpl_id = H5P_DEFAULT;
			break;
		case H5VL_ATTR_GET_INFO:
		{
			H5A_info_t* ainfo = args->args.get_info.ainfo;
			void *space, *type;
			hid_t sid, tid;

            if (!j_hdf5_get_bson_metadata(attribute->attr.ts, &b, &value))
			{
				return -1;
            }

            j_hdf5_deserialize_attribute(&b, &type, &space);
			sid = H5Sdecode(space);
			tid = H5Tdecode(type);

			ainfo->corder_valid = 0;
			ainfo->corder = 0;
			ainfo->cset = H5Tget_cset(tid);
			ainfo->data_size = H5Sget_simple_extent_npoints(sid) * H5Tget_size(tid);

			H5Sclose(sid);
			H5Tclose(tid);
			g_free(space);
			g_free(type);
		}
		break;
		case H5VL_ATTR_GET_NAME:
		{
			strncpy(args->args.get_name.buf, attribute->name, args->args.get_name.buf_size);
			if (args->args.get_name.attr_name_len)
				*args->args.get_name.attr_name_len = strlen(attribute->name);
			ret_value = (herr_t)strlen(attribute->name);
		}
		break;
		case H5VL_ATTR_GET_SPACE:
		{
			hid_t* ret_id = &(args->args.get_space.space_id);
			void* space;

            if (j_hdf5_get_bson_metadata(attribute->attr.ts, &b, &value))
			{
				space = j_hdf5_deserialize_space(&b);
				*ret_id = H5Sdecode(space);
				g_free(space);
			}
		}
		break;
		case H5VL_ATTR_GET_STORAGE_SIZE:
		{
			*(args->args.get_storage_size.data_size) = attribute->attr.data_size;
		}
		break;
		case H5VL_ATTR_GET_TYPE:
		{
			hid_t* ret_id = &(args->args.get_type.type_id);
			void* type;

            if (j_hdf5_get_bson_metadata(attribute->attr.ts, &b, &value))
			{
				type = j_hdf5_deserialize_type(&b);
				*ret_id = H5Tdecode(type);
				g_free(type);
			}
		}
		break;
		default:
			g_warning("%s: unsupported attribute get operation", G_STRFUNC);
			ret_value = -1;
	}

	return ret_value;
}

static herr_t
H5VL_julea_attr_specific(void* obj, const H5VL_loc_params_t* loc_params, H5VL_attr_specific_args_t* args, hid_t dxpl_id, void** req)
{
	(void)dxpl_id;
	(void)req;

	switch (args->op_type)
	{
		case H5VL_ATTR_DELETE:
		{
			g_autoptr(JBatch) batch = j_batch_new(j_hdf5_semantics);
			g_autofree gchar* location = j_hdf5_get_path_from_parent(obj, loc_params->obj_type, args->args.del.name);
			g_autofree gchar* tsloc = NULL;
			g_autoptr(JKV) kv = NULL;
			g_autoptr(JKV) ts = NULL;

            tsloc = j_hdf5_get_ts_key(location);
			kv = j_kv_new(J_HDF5_BACKEND, location);
			ts = j_kv_new(J_HDF5_BACKEND, tsloc);
			j_kv_delete(kv, batch);
			j_kv_delete(ts, batch);

			if (!j_batch_execute(batch))
				return -1;

			return 0;
		}
		case H5VL_ATTR_EXISTS:
            {
			g_autofree gchar* location = j_hdf5_get_path_from_parent(obj, loc_params->obj_type, args->args.exists.name);
			g_autofree gchar* tsloc = j_hdf5_get_ts_key(location);
			g_autoptr(JKV) ts = j_kv_new(J_HDF5_BACKEND, tsloc);
			g_autofree gpointer value = NULL;
			guint32 len = 0;

			value = j_hdf5_get_kv_data(ts, &len);
			if (value)
			{
				*args->args.exists.exists = TRUE;
			}
			else
			{
				*args->args.exists.exists = FALSE;
			}
			return 0;
		}
		case H5VL_ATTR_ITER:
		{
			H5VL_attr_iterate_args_t* a = &(args->args.iterate);
			char* prefix = NULL;
			g_autoptr(JKVIterator) iterator = NULL;
			herr_t ret = 0;
			g_autofree char* search_prefix = NULL;

			// Determine prefix from parent object
			JHDF5Object* parent = (JHDF5Object*)obj;
			prefix = g_strdup(parent->path);

			search_prefix = g_strdup_printf("%s/", prefix);
			g_free(prefix);

			iterator = j_kv_iterator_new(J_HDF5_BACKEND, search_prefix);
			if (!iterator)
			{
				return -1;
			}

			while (j_kv_iterator_next(iterator))
			{
				const char* key = NULL;
				gconstpointer value;
				guint32 len;
				g_autofree char* attr_name = NULL;
				char* base = NULL;
				H5A_info_t ainfo;
				bson_t b[1];
				void* space_buf;
				void* type_buf;
				hid_t sid, tid;

				key = j_kv_iterator_get(iterator, &value, &len);
                if (!j_hdf5_is_valid_child_key(key, search_prefix, TRUE))
				{
					continue;
				}

				base = g_path_get_basename(key);
				attr_name = g_strndup(base, strlen(base) - 3); // remove '_ts'
				g_free(base);

				bson_init_static(b, value, len);
				space_buf = j_hdf5_deserialize_space(b);
				type_buf = j_hdf5_deserialize_type(b);

				sid = H5Sdecode(space_buf);
				tid = H5Tdecode(type_buf);

				ainfo.corder_valid = 0;
				ainfo.corder = 0;
				if (H5Tget_class(tid) == H5T_STRING)
					ainfo.cset = H5Tget_cset(tid);
				else
					ainfo.cset = H5T_CSET_ASCII;
				ainfo.data_size = (hsize_t)H5Sget_simple_extent_npoints(sid) * H5Tget_size(tid);

				ret = a->op(H5I_INVALID_HID, attr_name, &ainfo, a->op_data);

				H5Sclose(sid);
				H5Tclose(tid);
				g_free(space_buf);
				g_free(type_buf);

				if (ret != 0)
				{
					break;
				}
			}

			return ret;
		}
		case H5VL_ATTR_RENAME:
		case H5VL_ATTR_DELETE_BY_IDX:
		default:
			return -1;
	}
}

/**
 * Closes the attribute
 **/
static herr_t
H5VL_julea_attr_close(void* attr, hid_t dxpl_id, void** req)
{
	(void)dxpl_id;
	(void)req;

	j_hdf5_object_free((JHDF5Object*)attr);

	return 1;
}


/**
 * Creates a new file
 *
 * \return file The new file
 **/
static void*
H5VL_julea_file_create(const char* fname, unsigned flags, hid_t fcpl_id, hid_t fapl_id, hid_t dxpl_id, void** req)
{
	JHDF5Object* file;

	(void)fcpl_id;
	(void)fapl_id;
	(void)dxpl_id;
	(void)req;

	if (flags & H5F_ACC_EXCL)
	{
		g_autoptr(JBatch) check_batch = j_batch_new(j_hdf5_semantics);
		g_autoptr(JKV) kv = j_kv_new(J_HDF5_BACKEND, fname);
		gpointer get_value = NULL;
		guint32 get_len = 0;
		j_kv_get(kv, &get_value, &get_len, check_batch);
		if (j_batch_execute(check_batch))
		{
			g_free(get_value);
			return NULL;
		}
	}

	file = j_hdf5_object_new(J_HDF5_TYPE_FILE, g_strdup(fname), g_strdup(fname));

    j_hdf5_kv_put_bson(file->kv, j_hdf5_serialize_file());

	return file;
}

/**
 * Opens a file
 *
 * \return file The file
 **/
static void*
H5VL_julea_file_open(const char* fname, unsigned flags, hid_t fapl_id, hid_t dxpl_id, void** req)
{
	JHDF5Object* file;
	g_autoptr(JBatch) batch = NULL;
    g_autofree gpointer value = NULL;
	guint32 len = 0;

	(void)flags;
	(void)fapl_id;
	(void)dxpl_id;
	(void)req;

    file = j_hdf5_object_new(J_HDF5_TYPE_FILE, g_strdup(fname), g_strdup(fname));

    value = j_hdf5_get_kv_data(file->kv, &len);
    if (!value)
	{
		j_hdf5_object_free(file);
		return NULL;
	}

	return file;
}

static herr_t
H5VL_julea_file_specific(void* obj, H5VL_file_specific_args_t* args, hid_t dxpl_id, void** req)
{
	(void)obj;
	(void)dxpl_id;
	(void)req;

	switch (args->op_type)
	{
		case H5VL_FILE_DELETE:
		{
			g_autoptr(JKV) kv = j_kv_new(J_HDF5_BACKEND, args->args.del.filename);
			g_autoptr(JBatch) batch = j_batch_new(j_hdf5_semantics);
			j_kv_delete(kv, batch);
			if (!j_batch_execute(batch))
			{
				return -1;
			}
			return 0;
		}
		case H5VL_FILE_IS_ACCESSIBLE:
        {
			g_autoptr(JKV) kv = j_kv_new(J_HDF5_BACKEND, args->args.is_accessible.filename);
			g_autofree gpointer value = NULL;
			guint32 len = 0;

			value = j_hdf5_get_kv_data(kv, &len);
			if (value)
			{
				*args->args.is_accessible.accessible = TRUE;
			}
			else
			{
				*args->args.is_accessible.accessible = FALSE;
			}
			return 0;
		}
		case H5VL_FILE_FLUSH:
		case H5VL_FILE_REOPEN:
		case H5VL_FILE_IS_EQUAL:
		default:
			return -1;
	}
}

/**
 * Closes the file
 **/
static herr_t
H5VL_julea_file_close(void* file, hid_t dxpl_id, void** req)
{
	(void)dxpl_id;
	(void)req;

	j_hdf5_object_free((JHDF5Object*)file);

	return 1;
}

/**
 * Creates a new group
 *
 * \return group The new group
 **/

static void*
H5VL_julea_group_create(void* obj, const H5VL_loc_params_t* loc_params, const char* name, hid_t lcpl_id, hid_t gcpl_id, hid_t gapl_id, hid_t dxpl_id, void** req)
{
	JHDF5Object* group;
	char* location;

	(void)lcpl_id;
	(void)gcpl_id;
	(void)gapl_id;
	(void)dxpl_id;
	(void)req;

	location = j_hdf5_get_path_from_parent(obj, loc_params->obj_type, name);
	group = j_hdf5_object_new(J_HDF5_TYPE_GROUP, location, g_strdup(name));

    j_hdf5_kv_put_bson(group->kv, j_hdf5_serialize_group());

	return group;
}


/**
 * Opens a group
 *
 * \return group The group
 **/
static void*
H5VL_julea_group_open(void* obj, const H5VL_loc_params_t* loc_params, const char* name, hid_t gapl_id, hid_t dxpl_id, void** req)
{
	JHDF5Object* group;
	char* location;
	g_autoptr(JBatch) batch = NULL;
	gpointer value = NULL;
    bson_t b;

	(void)gapl_id;
	(void)dxpl_id;
	(void)req;

	batch = j_batch_new(j_hdf5_semantics);

	location = j_hdf5_get_path_from_parent(obj, loc_params->obj_type, name);
	group = j_hdf5_object_new(J_HDF5_TYPE_GROUP, location, g_strdup(name));

    if (j_hdf5_get_bson_metadata(group->kv, &b, &value))
	{
		bson_iter_t iter;
		int32_t type = -1;

		bson_iter_init(&iter, &b);
		if (bson_iter_find(&iter, J_HDF5_KEY_TYPE))
		{
			type = bson_iter_int32(&iter);
		}

		if (type == J_HDF5_TYPE_LINK)
		{
			enum JHDF5LinkType link_type;
			char* target = NULL;
			j_hdf5_deserialize_link(&b, &link_type, &target);

            g_free(group->path);
			j_kv_unref(group->kv);
			group->path = j_hdf5_resolve_path(obj, loc_params->obj_type, target);
			g_free(target);
			
			group->kv = j_kv_new(J_HDF5_BACKEND, group->path);

			g_free(value);
			value = NULL;

            if (!j_hdf5_get_bson_metadata(group->kv, &b, &value))
			{
				goto error;
			}
			bson_iter_init(&iter, &b);
			if (bson_iter_find(&iter, J_HDF5_KEY_TYPE))
			{
				type = bson_iter_int32(&iter);
			}
		}

		if (type != J_HDF5_TYPE_GROUP)
		{
			goto error;
		}

		g_free(value);
	}
	else
	{
		j_hdf5_object_free(group);
		return NULL;
	}

	return group;

error:
	g_free(value);
	j_hdf5_object_free(group);
	return NULL;
}

static herr_t
H5VL_julea_group_specific(void* obj, H5VL_group_specific_args_t* args, hid_t dxpl_id, void** req)
{
	(void)obj;
	(void)args;
	(void)dxpl_id;
	(void)req;
	return -1;
}

/**
 * Closes the group
 **/
static herr_t
H5VL_julea_group_close(void* grp, hid_t dxpl_id, void** req)
{
	(void)dxpl_id;
	(void)req;

	j_hdf5_object_free((JHDF5Object*)grp);

	return 1;
}

/**
 * Creates a new dataset
 *
 * \return dset The new dataset
 **/
static void*
H5VL_julea_dataset_create(void* obj, const H5VL_loc_params_t* loc_params, const char* name, hid_t lcpl_id, hid_t type_id, hid_t space_id, hid_t dcpl_id, hid_t dapl_id, hid_t dxpl_id, void** req)
{
	J_TRACE_FUNCTION(NULL);

	JHDF5Object* dset;
	char* location;
	g_autofree gchar* space_buf = NULL;
	gsize space_size;
	g_autofree gchar* type_buf = NULL;
	gsize type_size;
	g_autoptr(JBatch) batch = NULL;
	gchar* tsloc;

	(void)lcpl_id;
	(void)dcpl_id;
	(void)dapl_id;
	(void)dxpl_id;
	(void)req;

	location = j_hdf5_get_path_from_parent(obj, loc_params->obj_type, name);
	dset = j_hdf5_object_new(J_HDF5_TYPE_DATASET, location, g_strdup(name));
	
	dset->dataset.distribution = j_distribution_new(J_DISTRIBUTION_ROUND_ROBIN);

	type_buf = j_hdf5_serialize_type(type_id, &type_size);
	space_buf = j_hdf5_serialize_space(space_id, &space_size);

    dset->dataset.data_size = j_hdf5_calculate_storage_size(type_id, space_id);

	batch = j_batch_new(j_hdf5_semantics);
	dset->dataset.object = j_distributed_object_new(J_HDF5_BACKEND, dset->path, dset->dataset.distribution);
	j_distributed_object_create(dset->dataset.object, batch);
	if (!j_batch_execute(batch))
	{
		return NULL;
	}

    tsloc = j_hdf5_get_data_key(dset->path);
	dset->kv = j_kv_new(J_HDF5_BACKEND, tsloc);
	g_free(tsloc);

	j_hdf5_kv_put_bson(dset->kv, j_hdf5_serialize_dataset(type_buf, type_size, space_buf, space_size, dset->dataset.data_size, dset->dataset.distribution));

	return dset;
}

/**
 * Opens a dataset
 *
 * \return dset The dataset
 **/
static void*
H5VL_julea_dataset_open(void* obj, const H5VL_loc_params_t* loc_params, const char* name, hid_t dapl_id, hid_t dxpl_id, void** req)
{
	JHDF5Object* dset;
	char* location;
	g_autoptr(JBatch) batch = NULL;
	char* tsloc;
	gpointer value;
	guint32 len;

	(void)dapl_id;
	(void)dxpl_id;
	(void)req;

	location = j_hdf5_get_path_from_parent(obj, loc_params->obj_type, name);
	dset = j_hdf5_object_new(J_HDF5_TYPE_DATASET, location, g_strdup(name));

    tsloc = j_hdf5_get_data_key(dset->path);
	dset->kv = j_kv_new(J_HDF5_BACKEND, tsloc);
	g_free(tsloc);

	value = j_hdf5_get_kv_data(dset->kv, &len);
	if (value)
	{
		bson_t kvdata[1];
		bson_init_static(kvdata, value, len);
		j_hdf5_deserialize_dataset(kvdata, &(dset->dataset.distribution), &(dset->dataset.data_size));
		g_free(value);
	}

	dset->dataset.object = j_distributed_object_new(J_HDF5_BACKEND, dset->path, dset->dataset.distribution);

	return dset;
}

static herr_t
j_hdf5_dataset_io_helper(JHDF5Object* d, hid_t mem_type_id, hid_t mem_space_id, hid_t file_space_id, void* buf, JBatch* batch, gboolean is_write)
{
	hid_t dset_space_id;
	g_autoptr(GArray) mem_space_arr = NULL;
	g_autoptr(GArray) file_space_arr = NULL;
	size_t elmt_size;
	char* p_buf;
	guint mem_idx = 0;
	guint file_idx = 0;
	guint64 mem_off = 0;
	guint64 file_off = 0;

	dset_space_id = j_hdf5_get_dataset_space(d);
	if (dset_space_id < 0)
	{
		return -1;
	}

	mem_space_arr = j_hdf5_space_to_range(mem_space_id, dset_space_id);
	file_space_arr = j_hdf5_space_to_range(file_space_id, dset_space_id);
	H5Sclose(dset_space_id);

	if (!mem_space_arr || !file_space_arr)
	{
		return -1;
	}

	elmt_size = H5Tget_size(mem_type_id);
	p_buf = buf;

	while (mem_idx < mem_space_arr->len && file_idx < file_space_arr->len)
	{
		JHDF5IndexRange* mem_range = &g_array_index(mem_space_arr, JHDF5IndexRange, mem_idx);
		JHDF5IndexRange* file_range = &g_array_index(file_space_arr, JHDF5IndexRange, file_idx);

		guint64 mem_rem = (mem_range->stop - mem_range->start + 1) - mem_off;
		guint64 file_rem = (file_range->stop - file_range->start + 1) - file_off;
		guint64 chunk_elems = MIN(mem_rem, file_rem);
		guint64 bytes_done = 0;

		if (is_write)
			j_distributed_object_write(d->dataset.object, p_buf, chunk_elems * elmt_size, (file_range->start + file_off) * elmt_size, &bytes_done, batch);
		else
			j_distributed_object_read(d->dataset.object, p_buf, chunk_elems * elmt_size, (file_range->start + file_off) * elmt_size, &bytes_done, batch);

		p_buf += chunk_elems * elmt_size;
		mem_off += chunk_elems;
		file_off += chunk_elems;

		if (mem_off == (mem_range->stop - mem_range->start + 1)) { mem_idx++; mem_off = 0; }
		if (file_off == (file_range->stop - file_range->start + 1)) { file_idx++; file_off = 0; }
	}

	return j_batch_execute(batch) ? 0 : -1;
}

static herr_t
H5VL_julea_dataset_read(size_t count, void* dset[], hid_t mem_type_id[], hid_t mem_space_id[],
			 hid_t file_space_id[], hid_t dxpl_id, void* buf[], void** req)
{
	g_autoptr(JBatch) batch = NULL;
	(void)dxpl_id;
	(void)req;

	g_return_val_if_fail(count == 1, -1);
	batch = j_batch_new(j_hdf5_semantics);
	return j_hdf5_dataset_io_helper((JHDF5Object*)dset[0], mem_type_id[0], mem_space_id[0], file_space_id[0], buf[0], batch, FALSE);
}

/**
 * Provides get Functions of the dataset
 *
 * \return ret_value The error code
 **/
static herr_t
H5VL_julea_dataset_get(void* dset, H5VL_dataset_get_args_t* args, hid_t dxpl_id, void** req)
{
	J_TRACE_FUNCTION(NULL);

	herr_t ret_value = 0;
	JHDF5Object* d;
	g_autoptr(JBatch) batch = NULL;

	gpointer value;

	(void)dxpl_id;
	(void)req;

	d = (JHDF5Object*)dset;

	switch (args->op_type)
	{
        case H5VL_DATASET_GET_SPACE:
		{
			hid_t* ret_id = &(args->args.get_space.space_id);
			bson_t b;
			void* space;

			if (j_hdf5_get_bson_metadata(d->kv, &b, &value))
			{
				space = j_hdf5_deserialize_space(&b);
				*ret_id = H5Sdecode(space);
				g_free(space);
			}
		}
		break;
		case H5VL_DATASET_GET_TYPE:
		{
			hid_t* ret_id = &(args->args.get_type.type_id);
			void* type;
            bson_t b;

			if (j_hdf5_get_bson_metadata(d->kv, &b, &value))
			{
				type = j_hdf5_deserialize_type(&b);
				*ret_id = H5Tdecode(type);
				g_free(type);
			}
		}
		break;

        case H5VL_DATASET_GET_STORAGE_SIZE:
			*(args->args.get_storage_size.storage_size) = d->dataset.data_size;
			break;

		case H5VL_DATASET_GET_SPACE_STATUS:
		case H5VL_DATASET_GET_DAPL:
		case H5VL_DATASET_GET_DCPL:
		default:
			g_error("unsupported type %s:%d\n", __FILE__, __LINE__);
			ret_value = -1;
	}

	return ret_value;
}

static herr_t
H5VL_julea_dataset_specific(void* obj, H5VL_dataset_specific_args_t* args, hid_t dxpl_id, void** req)
{
	(void)dxpl_id;
	(void)req;

	switch (args->op_type) {
	case H5VL_DATASET_SET_EXTENT:
	{
		JHDF5Object* dset = (JHDF5Object*)obj;
		g_autofree void* value = NULL;
		bson_t b;
		g_autofree void* type_buf = NULL;
		g_autofree void* space_buf = NULL;
		size_t type_size, space_size;
		hid_t type_id, space_id;
		int rank;
		g_autofree hsize_t* maxdims = NULL;
		bson_iter_t iter;

        if (!j_hdf5_get_bson_metadata(dset->kv, &b, &value))
			return -1;

        j_hdf5_deserialize_attribute(&b, &type_buf, &space_buf);

        bson_iter_init_find(&iter, &b, J_HDF5_KEY_TSIZE);
		type_size = bson_iter_int32(&iter);

		type_id = H5Tdecode(type_buf);
		space_id = H5Sdecode(space_buf);

		rank = H5Sget_simple_extent_ndims(space_id);
		if (rank > 0)
		{
			maxdims = g_new(hsize_t, rank);
			H5Sget_simple_extent_dims(space_id, NULL, maxdims);
		}
		else
		{
			maxdims = NULL;
		}

		if (rank < 0 || H5Sset_extent_simple(space_id, rank, args->args.set_extent.size, maxdims) < 0) {
			H5Tclose(type_id);
			H5Sclose(space_id);
			return -1;
		}

		g_free(space_buf);
		space_buf = j_hdf5_serialize_space(space_id, &space_size);
		H5Sclose(space_id);

		dset->dataset.data_size = H5Tget_size(type_id);
		for (int i = 0; i < rank; i++)
			dset->dataset.data_size *= args->args.set_extent.size[i];

		j_hdf5_kv_put_bson(dset->kv, j_hdf5_serialize_dataset(type_buf, type_size, space_buf, space_size, dset->dataset.data_size, dset->dataset.distribution));

		H5Tclose(type_id);
		return 0;
	}
	case H5VL_DATASET_FLUSH:
	case H5VL_DATASET_REFRESH:
	default:
		return -1;
	}
}

static herr_t
H5VL_julea_dataset_write(size_t count, void* dset[], hid_t mem_type_id[], hid_t mem_space_id[],
			 hid_t file_space_id[], hid_t dxpl_id, const void* buf[], void** req)
{
	g_autoptr(JBatch) batch = NULL;
	void* buffer;
	(void)dxpl_id;
	(void)req;

	g_return_val_if_fail(count == 1, -1);
	batch = j_batch_new(j_hdf5_semantics);
	buffer = (void*)(uintptr_t)buf[0];
	return j_hdf5_dataset_io_helper((JHDF5Object*)dset[0], mem_type_id[0], mem_space_id[0], file_space_id[0], buffer, batch, TRUE);
}

/**
 * Closes the dataset
 **/
static herr_t
H5VL_julea_dataset_close(void* dset, hid_t dxpl_id __attribute__((unused)), void** req __attribute__((unused)))
{
	j_hdf5_object_free((JHDF5Object*)dset);
	return 0;
}

static void*
H5VL_julea_datatype_commit(void* obj, const H5VL_loc_params_t* loc_params, const char* name, hid_t type_id, hid_t lcpl_id, hid_t tcpl_id, hid_t tapl_id, hid_t dxpl_id, void** req)
{
	JHDF5Object* type;
	char* location;
	size_t type_size;
	g_autofree char* type_buf = NULL;

	(void)lcpl_id;
	(void)tcpl_id;
	(void)tapl_id;
	(void)dxpl_id;
	(void)req;

	location = j_hdf5_get_path_from_parent(obj, loc_params->obj_type, name);
	type = j_hdf5_object_new(J_HDF5_TYPE_DATATYPE, location, g_strdup(name));

	H5Tencode(type_id, NULL, &type_size);
	type_buf = g_malloc(type_size);
	H5Tencode(type_id, (void*)type_buf, &type_size);

	if (!j_hdf5_kv_put_bson(type->kv, j_hdf5_serialize_datatype(type_buf, type_size)))
	{
		j_hdf5_object_free(type);
		return NULL;
	}

	return type;
}

static void*
H5VL_julea_datatype_open(void* obj, const H5VL_loc_params_t* loc_params, const char* name, hid_t tapl_id, hid_t dxpl_id, void** req)
{
	JHDF5Object* type;
	char* location;
    g_autofree gpointer value = NULL;
	guint32 len = 0;

	(void)tapl_id;
	(void)dxpl_id;
	(void)req;

	location = j_hdf5_get_path_from_parent(obj, loc_params->obj_type, name);
	type = j_hdf5_object_new(J_HDF5_TYPE_DATATYPE, location, g_strdup(name));

    value = j_hdf5_get_kv_data(type->kv, &len);
	if (!value)
	{
		j_hdf5_object_free(type);
		return NULL;
	}

	return type;
}

static herr_t
H5VL_julea_datatype_get(void* obj, H5VL_datatype_get_args_t* args, hid_t dxpl_id, void** req)
{
    JHDF5Object* type = (JHDF5Object*)obj;
    g_autofree gpointer value = NULL;
	bson_t b;
    void* type_data;
    hid_t type_id;

	(void)dxpl_id;
	(void)req;

    if (!j_hdf5_get_bson_metadata(type->kv, &b, &value))
	{
		return -1;
	}

	type_data = j_hdf5_deserialize_type(&b);
	if (!type_data)
	{
		return -1;
	}

	type_id = H5Tdecode(type_data);
	g_free(type_data);

	switch (args->op_type)
	{
		case H5VL_DATATYPE_GET_BINARY:
			H5Tencode(type_id, args->args.get_binary.buf, &args->args.get_binary.buf_size);
			break;
		case H5VL_DATATYPE_GET_BINARY_SIZE:
			H5Tencode(type_id, NULL, args->args.get_binary_size.size);
			break;
        case H5VL_DATATYPE_GET_TCPL:
		default:
			H5Tclose(type_id);
			return -1;
	}

	H5Tclose(type_id);
	return 0;
}

static herr_t
H5VL_julea_datatype_specific(void* obj, H5VL_datatype_specific_args_t* args, hid_t dxpl_id, void** req)
{
    J_TRACE_FUNCTION(NULL);

 	(void)obj;
 	(void)dxpl_id;
 	(void)req;

	switch (args->op_type) {
		case H5VL_DATATYPE_FLUSH:
		case H5VL_DATATYPE_REFRESH:
			/* The julea-kv connector does not cache datatype metadata in its
			 * internal structures; it is always read from the backing store.
			 * Therefore, flush and refresh are no-ops. */
			return 0;
		default:
			break;
	}

	return -1;
}

static herr_t
H5VL_julea_datatype_close(void* dt, hid_t dxpl_id, void** req)
{
	(void)dxpl_id;
	(void)req;

	j_hdf5_object_free((JHDF5Object*)dt);

	return 0;
}

static const H5VL_class_t H5VL_julea_g;

static herr_t
H5VL_julea_introspect_get_conn_cls(void* obj, H5VL_get_conn_lvl_t lvl, const struct H5VL_class_t** conn_cls)
{
	(void)obj;
	(void)lvl;

	*conn_cls = &H5VL_julea_g;

	return 0;
}

static herr_t
H5VL_julea_introspect_opt_query(void* obj, H5VL_subclass_t cls, int opt_type, uint64_t* flags)
{
	(void)obj;
	(void)cls;
	(void)opt_type;

	// defines which optional callbacks are working
	// see H5VLpublic.h for flags and `H5VL__native_introspect_opt_query` in H5VLnative_introspect.c as a comprehensive example
	*flags = 0;

	return 0;
}

static herr_t
H5VL_julea_link_create(H5VL_link_create_args_t* args, void* obj, const H5VL_loc_params_t* loc_params, hid_t lcpl_id, hid_t lapl_id, hid_t dxpl_id, void** req)
{
	g_autofree char* link_path = NULL;
	const char* link_name = loc_params->loc_data.loc_by_name.name;
	bson_t* link_bson = NULL;

	J_TRACE_FUNCTION(NULL);

	(void)lcpl_id;
	(void)lapl_id;
	(void)dxpl_id;
	(void)req;

	link_path = j_hdf5_get_path_from_parent(obj, loc_params->obj_type, link_name);
	if (!link_path)
		return -1;

	switch (args->op_type)
	{
		case H5VL_LINK_CREATE_HARD:
			return -1;
		case H5VL_LINK_CREATE_SOFT:
			link_bson = j_hdf5_serialize_link(J_HDF5_LINK_TYPE_SOFT, args->args.soft.target);
			break;
		case H5VL_LINK_CREATE_UD:
			g_warning("User defined links not supported");
			return -1;
		default:
			g_assert_not_reached();
			return -1;
	}

	if (link_bson)
	{
		g_autoptr(JKV) kv = j_kv_new(J_HDF5_BACKEND, link_path);
		if (!j_hdf5_kv_put_bson(kv, link_bson))
		{
			return -1;
		}
	}

	return 0;
}

static herr_t
H5VL_julea_link_get(void* obj, const H5VL_loc_params_t* loc_params, H5VL_link_get_args_t* args, hid_t dxpl_id, void** req)
{
	g_autofree char* link_path = NULL;
	const char* link_name = loc_params->loc_data.loc_by_name.name;
	g_autoptr(JKV) kv = NULL;
	g_autoptr(JBatch) batch = NULL;
	gpointer value = NULL;
	bson_t b;
	enum JHDF5LinkType link_type;
	char* target = NULL;

	J_TRACE_FUNCTION(NULL);

	(void)dxpl_id;
	(void)req;

	link_path = j_hdf5_get_path_from_parent(obj, loc_params->obj_type, link_name);
	if (!link_path)
		return -1;

	kv = j_kv_new(J_HDF5_BACKEND, link_path);
    if (!j_hdf5_get_bson_metadata(kv, &b, &value))
	{
		return -1;
	}
	j_hdf5_deserialize_link(&b, &link_type, &target);

	g_free(value);

	switch (args->op_type)
	{
		case H5VL_LINK_GET_INFO:
		{
			H5L_info2_t* linfo = args->args.get_info.linfo;
			linfo->type = (link_type == J_HDF5_LINK_TYPE_HARD) ? H5L_TYPE_HARD : H5L_TYPE_SOFT;
			linfo->cset = H5T_CSET_UTF8;
			linfo->corder_valid = 0;
			linfo->corder = 0;
			memset(&linfo->u.token, 0, sizeof(H5O_token_t));
			if (link_type == J_HDF5_LINK_TYPE_SOFT)
			{
				linfo->u.val_size = strlen(target) + 1;
			}
			break;
		}
		case H5VL_LINK_GET_VAL:
		{
			if (link_type == J_HDF5_LINK_TYPE_SOFT)
			{
				strncpy(args->args.get_val.buf, target, args->args.get_val.buf_size);
			}
			break;
		}
		case H5VL_LINK_GET_NAME:
		default:
			g_free(target);
			g_assert_not_reached();
			return -1;
	}

	g_free(target);
	return 0;
}

static herr_t
H5VL_julea_link_specific(void* obj, const H5VL_loc_params_t* loc_params, H5VL_link_specific_args_t* args, hid_t dxpl_id, void** req)
{
	g_autofree char* link_path = NULL;
	const char* link_name = NULL;
	g_autoptr(JKV) kv = NULL;
	g_autoptr(JBatch) batch = NULL;

	J_TRACE_FUNCTION(NULL);

	(void)dxpl_id;
	(void)req;

	if (loc_params->type == H5VL_OBJECT_BY_NAME)
	{
		link_name = loc_params->loc_data.loc_by_name.name;
		link_path = j_hdf5_get_path_from_parent(obj, loc_params->obj_type, link_name);
		if (!link_path)
			return -1;
	}

	switch (args->op_type)
	{
		case H5VL_LINK_DELETE:
		{
			if (!link_path)
				return -1;

			kv = j_kv_new(J_HDF5_BACKEND, link_path);
			batch = j_batch_new(j_hdf5_semantics);
			j_kv_delete(kv, batch);
			if (!j_batch_execute(batch))
			{
				return -1;
			}
			return 0;
		}
		case H5VL_LINK_EXISTS:
		{
            g_autofree gpointer value = NULL;
			guint32 len = 0;
            g_autoptr(JKV) kv_exists = NULL;
			if (!link_path)
				return -1;

			kv_exists = j_kv_new(J_HDF5_BACKEND, link_path);
			value = j_hdf5_get_kv_data(kv_exists, &len);
			if (value)
			{
				*args->args.exists.exists = TRUE;
			}
			else
			{
				*args->args.exists.exists = FALSE;
			}
			return 0;
		}
        case H5VL_LINK_ITER:
		{
			H5VL_link_iterate_args_t* a = &(args->args.iterate);
			char* prefix = NULL;
			g_autoptr(JKVIterator) iterator = NULL;
			herr_t ret = 0;
			g_autofree char* search_prefix = NULL;
			JHDF5Object* parent = (JHDF5Object*)obj;

			if (parent->type == J_HDF5_TYPE_FILE)
				prefix = g_strdup(parent->name);
			else
				prefix = g_strdup(parent->path);

			search_prefix = g_strdup_printf("%s/", prefix);
			g_free(prefix);

			iterator = j_kv_iterator_new(J_HDF5_BACKEND, search_prefix);
			if (!iterator)
			{
				return -1;
			}

			while (j_kv_iterator_next(iterator))
			{
				const char* key = NULL;
				gconstpointer value;
				guint32 len;
				g_autofree char* iter_link_name = NULL;
				char* base = NULL;
				bson_t b;
				bson_iter_t iter;
				int32_t type = -1;

				key = j_kv_iterator_get(iterator, &value, &len);
				if (!j_hdf5_is_valid_child_key(key, search_prefix, FALSE))
				{
					continue;
				}

				// Check type to filter out attributes (which have no BSON type field in the main key)
				if (bson_init_static(&b, value, len))
				{
					if (bson_iter_init_find(&iter, &b, J_HDF5_KEY_TYPE))
					{
						type = bson_iter_int32(&iter);
					}
				}

				if (type == -1 || type == J_HDF5_TYPE_ATTRIBUTE)
				{
					continue;
				}

				if (g_str_has_suffix(key, "_data"))
				{
					base = g_path_get_basename(key);
					iter_link_name = g_strndup(base, strlen(base) - 5);
					g_free(base);
				}
				else
				{
					base = g_path_get_basename(key);
					iter_link_name = g_strdup(base);
					g_free(base);
				}

				ret = a->op(H5I_INVALID_HID, iter_link_name, NULL, a->op_data);

				if (ret != 0)
				{
					break;
				}
			}

			return ret;
		}
		default:
			return -1;
	}
}

static void*
H5VL_julea_object_open(void* obj, const H5VL_loc_params_t* loc_params, H5I_type_t* opened_type, hid_t dxpl_id, void** req)
{
	J_TRACE_FUNCTION(NULL);
	g_autofree char* path = j_hdf5_get_path_from_parent(obj, loc_params->obj_type, loc_params->loc_data.loc_by_name.name);
	g_autofree gpointer value = NULL;
	JHDF5Object* new_obj = NULL;
	guint32 len = 0;
	int32_t type = -1;

	(void)dxpl_id; (void)req;

	if (!path) return NULL;

	/* Check for Group/Link metadata at path, then fallback to Dataset data key */
	g_autoptr(JKV) kv_meta = j_kv_new(J_HDF5_BACKEND, path);
	if ((value = j_hdf5_get_kv_data(kv_meta, &len)) != NULL)
	{
		bson_t b;
		bson_iter_t iter;
		bson_init_static(&b, value, len);
		if (bson_iter_init_find(&iter, &b, J_HDF5_KEY_TYPE))
			type = bson_iter_int32(&iter);
	}
	else 
	{
		g_autofree char* dset_path = j_hdf5_get_data_key(path);
		g_autoptr(JKV) kv_dset = j_kv_new(J_HDF5_BACKEND, dset_path);
		if ((value = j_hdf5_get_kv_data(kv_dset, &len)) != NULL)
			type = J_HDF5_TYPE_DATASET;
	}

	if (type == -1 || type == J_HDF5_TYPE_LINK) return NULL;

	new_obj = j_hdf5_object_new((enum JHDF5Type)type, g_steal_pointer(&path), g_path_get_basename(path));
	*opened_type = (type == J_HDF5_TYPE_GROUP) ? H5I_GROUP : H5I_DATASET;

	if (type == J_HDF5_TYPE_DATASET)
	{
		bson_t kvdata;
		bson_init_static(&kvdata, value, len);
		j_hdf5_deserialize_dataset(&kvdata, &(new_obj->dataset.distribution), &(new_obj->dataset.data_size));
		new_obj->dataset.object = j_distributed_object_new(J_HDF5_BACKEND, new_obj->path, new_obj->dataset.distribution);
	}

	return new_obj;
}

static herr_t
H5VL_julea_object_get(void* obj, const H5VL_loc_params_t* loc_params, H5VL_object_get_args_t* args, hid_t dxpl_id, void** req)
{
	(void)obj;
	(void)loc_params;
	(void)args;
	(void)dxpl_id;
	(void)req;
	return -1;
}

static herr_t
H5VL_julea_object_specific(void* obj, const H5VL_loc_params_t* loc_params, H5VL_object_specific_args_t* args, hid_t dxpl_id, void** req)
{
	(void)obj;
	(void)loc_params;
	(void)args;
	(void)dxpl_id;
	(void)req;
	return -1;
}

static herr_t
H5VL_julea_introspect_get_cap_flags(const void* info, uint64_t* cap_flags)
{
	(void)info;

	*cap_flags = H5VL_JULEA_KV_CAP_FLAGS;

	return 0;
}

/**
 * Initializes the plugin
 *
 * \return err Error
 **/
static herr_t
H5VL_julea_init(hid_t vipl_id)
{
	(void)vipl_id;

	return 0;
}

/**
 * Terminates the plugin
 *
 * \return err Error
 **/
static herr_t
H5VL_julea_term(void)
{
	return 0;
}

/**
 * The class providing the functions to HDF5
 **/
static const H5VL_class_t H5VL_julea_g = {
	.version = 3,
	.value = JULEA,
	.name = "julea-kv",
	.cap_flags = H5VL_JULEA_KV_CAP_FLAGS,
	.conn_version = 1,
	.initialize = H5VL_julea_init,
	.terminate = H5VL_julea_term,
	.info_cls = {
		.size = 0,
		.copy = NULL,
		.cmp = NULL,
		.free = NULL,
		.to_str = NULL,
		.from_str = NULL,
	},
	.wrap_cls = {
		.get_object = NULL,
		.get_wrap_ctx = NULL,
		.wrap_object = NULL,
		.unwrap_object = NULL,
		.free_wrap_ctx = NULL,
	},
	.attr_cls = {
		.create = H5VL_julea_attr_create,
		.open = H5VL_julea_attr_open,
		.read = H5VL_julea_attr_read,
		.write = H5VL_julea_attr_write,
		.get = H5VL_julea_attr_get,
		.specific = H5VL_julea_attr_specific,
		.optional = NULL,
		.close = H5VL_julea_attr_close,
	},
	.dataset_cls = {
		.create = H5VL_julea_dataset_create,
		.open = H5VL_julea_dataset_open,
		.read = H5VL_julea_dataset_read,
		.write = H5VL_julea_dataset_write,
		.get = H5VL_julea_dataset_get,
		.specific = H5VL_julea_dataset_specific,
		.optional = NULL,
		.close = H5VL_julea_dataset_close,
	},
	.datatype_cls = {
		.commit = H5VL_julea_datatype_commit,
		.open = H5VL_julea_datatype_open,
		.get = H5VL_julea_datatype_get,
		.specific = H5VL_julea_datatype_specific,
		.optional = NULL,
		.close = H5VL_julea_datatype_close,
	},
	.file_cls = {
		.create = H5VL_julea_file_create,
		.open = H5VL_julea_file_open,
		.get = NULL,
		.specific = H5VL_julea_file_specific,
		.optional = NULL,
		.close = H5VL_julea_file_close,
	},
	.group_cls = {
		.create = H5VL_julea_group_create,
		.open = H5VL_julea_group_open,
		.get = NULL,
		.specific = H5VL_julea_group_specific,
		.optional = NULL,
		.close = H5VL_julea_group_close,
	},
	.link_cls = {
		.create = H5VL_julea_link_create,
		.copy = NULL,
		.move = NULL,
		.get = H5VL_julea_link_get,
		.specific = H5VL_julea_link_specific,
		.optional = NULL,
	},
	.object_cls = {
		.open = H5VL_julea_object_open,
		.copy = NULL,
		.get = H5VL_julea_object_get,
		.specific = H5VL_julea_object_specific,
		.optional = NULL,
	},
	.introspect_cls = {
		.get_conn_cls = H5VL_julea_introspect_get_conn_cls,
        .get_cap_flags = H5VL_julea_introspect_get_cap_flags,
		.opt_query = H5VL_julea_introspect_opt_query,
	},
	.request_cls = {
		.wait = NULL,
		.notify = NULL,
		.cancel = NULL,
		.specific = NULL,
		.optional = NULL,
		.free = NULL,
	},
	.blob_cls = {
		.put = NULL,
		.get = NULL,
		.specific = NULL,
		.optional = NULL,
	},
	.token_cls = {
		.cmp = NULL,
		.to_str = NULL,
		.from_str = NULL,
	},
	.optional = NULL
};

/**
 * Provides the plugin type
 **/
H5PL_type_t
H5PLget_plugin_type(void)
{
	return H5PL_TYPE_VOL;
}

/**
 * Provides a pointer to the plugin structure
 **/
const void*
H5PLget_plugin_info(void)
{
	return &H5VL_julea_g;
}

/// \todo separate JULEA-specific code from VOL code

static JSemantics* j_hdf5_semantics = NULL;

/// \todo copy and use GLib's G_DEFINE_CONSTRUCTOR/DESTRUCTOR
static void __attribute__((constructor)) j_hdf5_init(void);
static void __attribute__((destructor)) j_hdf5_fini(void);

/**
 * Initializes the HDF5 client.
 **/
static void
j_hdf5_init(void)
{
	if (j_hdf5_semantics != NULL)
	{
		return;
	}

	j_hdf5_semantics = j_semantics_new(J_SEMANTICS_TEMPLATE_DEFAULT);
}

/**
 * Shuts down the HDF5 client.
 **/
static void
j_hdf5_fini(void)
{
	if (j_hdf5_semantics == NULL)
	{
		return;
	}

	j_semantics_unref(j_hdf5_semantics);
	j_hdf5_semantics = NULL;
}

void
j_hdf5_set_semantics(JSemantics* semantics)
{
	j_semantics_unref(j_hdf5_semantics);

	if (semantics == NULL)
	{
		semantics = j_semantics_new(J_SEMANTICS_TEMPLATE_DEFAULT);
	}

	j_hdf5_semantics = j_semantics_ref(semantics);
}
